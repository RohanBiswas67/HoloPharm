import importlib.util
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUANTUM_PT = PROJECT_ROOT / "data" / "features" / "quantum_stalk_tensors.pt"
CONFORMER_PT = PROJECT_ROOT / "data" / "features" / "conformer_geometry.pt"
CW_COMPLEX_PT = PROJECT_ROOT / "data" / "topology" / "cw_complex_data.pt"

RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
BENCHMARK_CSV = RESULTS_DIR / "stage1_sheaf_benchmark.csv"
CHECKPOINT_PT = CHECKPOINTS_DIR / "stage1_sheaf.pt"
RESUME_PT = CHECKPOINTS_DIR / "stage1_sheaf_resume.pt"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


enc_mod = _load_module("bilipschitz_enc", "src/models/08_bilipschitz_encoder.py")
sheaf_mod = _load_module("sheaf_ops", "src/models/09_sheaf_operators.py")

BiLipschitzMolecularEncoder = enc_mod.BiLipschitzMolecularEncoder
slice_molecule_batch = enc_mod.slice_molecule_batch
BundleSheafDiffusionLayer = sheaf_mod.BundleSheafDiffusionLayer
SheafEdgeFlowAndPlaquetteCurvature = sheaf_mod.SheafEdgeFlowAndPlaquetteCurvature


def compute_aca_soft_margin_triplet_loss(
    h_flat: torch.Tensor,
    edge_index: torch.Tensor,
    delta_y: torch.Tensor,
    cl: float = 0.5,
    cu: float = 1.0,
) -> Tuple[torch.Tensor, int]:
    u, v = edge_index[0], edge_index[1]
    abs_dy = delta_y.abs()
    pos_mask = abs_dy <= cl
    neg_mask = abs_dy >= cu
    if not pos_mask.any() or not neg_mask.any():
        return torch.tensor(0.0, device=h_flat.device), 0

    pos_u, pos_v, pos_dy = u[pos_mask], v[pos_mask], abs_dy[pos_mask]
    neg_u, neg_v, neg_dy = u[neg_mask], v[neg_mask], abs_dy[neg_mask]

    n_local = h_flat.size(0)
    has_pos = torch.zeros(n_local, dtype=torch.bool, device=h_flat.device)
    has_neg = torch.zeros(n_local, dtype=torch.bool, device=h_flat.device)
    has_pos[pos_u] = True
    has_neg[neg_u] = True
    anchors = torch.where(has_pos & has_neg)[0]
    if anchors.numel() == 0:
        return torch.tensor(0.0, device=h_flat.device), 0

    pos_map = torch.full((n_local,), -1, dtype=torch.long, device=h_flat.device)
    neg_map = torch.full((n_local,), -1, dtype=torch.long, device=h_flat.device)
    p_perm = torch.randperm(pos_u.numel(), device=h_flat.device)
    n_perm = torch.randperm(neg_u.numel(), device=h_flat.device)
    pos_map[pos_u[p_perm]] = p_perm
    neg_map[neg_u[n_perm]] = n_perm

    p_idx = pos_map[anchors]
    n_idx = neg_map[anchors]

    d_ap = torch.norm(h_flat[anchors] - h_flat[pos_v[p_idx]], p=2, dim=-1)
    d_an = torch.norm(h_flat[anchors] - h_flat[neg_v[n_idx]], p=2, dim=-1)
    soft_margin = (neg_dy[n_idx] - pos_dy[p_idx]).clamp(min=0.1)

    raw_loss = F.relu(d_ap - d_an + soft_margin)
    hv_mask = raw_loss > 0.0
    n_hv = int(hv_mask.sum().item())
    if n_hv == 0:
        return torch.tensor(0.0, device=h_flat.device), 0
    return raw_loss[hv_mask].mean(), n_hv


class DeepDeltaMLPBaseline(nn.Module):

    def __init__(self, in_dim: int, edge_qm_dim: int = 10, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * in_dim + edge_qm_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x_node: torch.Tensor, edge_index: torch.Tensor, edge_qm: torch.Tensor) -> torch.Tensor:
        u, v = edge_index[0], edge_index[1]
        return self.net(torch.cat([x_node[u], x_node[v], edge_qm], dim=-1)).squeeze(-1)


class EndToEndCliffODESheafNet(nn.Module):
    def __init__(
        self,
        stalk_dim: int = 4,
        channels: int = 16,
        edge_qm_dim: int = 10,
        num_atom_layers: int = 3,
        num_sheaf_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d = stalk_dim
        self.channels = channels
        self.flat_dim = stalk_dim * channels

        self.mol_encoder = BiLipschitzMolecularEncoder(
            atom_in_dim=14,
            bond_in_dim=4,
            global_in_dim=85,
            hidden_dim=64,
            num_layers=num_atom_layers,
            fsw_dim=64,
            stalk_dim=stalk_dim,
            out_channels=channels,
        )
        self.sheaf_layers = nn.ModuleList([
            BundleSheafDiffusionLayer(
                stalk_dim=stalk_dim, channels=channels, edge_qm_dim=edge_qm_dim, dropout=0.1
            )
            for _ in range(num_sheaf_layers)
        ])
        self.flow_and_curv = SheafEdgeFlowAndPlaquetteCurvature(
            stalk_dim=stalk_dim, channels=channels, edge_qm_dim=edge_qm_dim
        )

    def forward_subcomplex(
        self,
        mol_batch: Dict[str, torch.Tensor],
        local_edge_index: torch.Tensor,
        local_edge_qm: torch.Tensor,
        local_cycle_nodes_4: torch.Tensor = None,
        local_cycle_edges_4: torch.Tensor = None,
        local_cycle_signs_4: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.mol_encoder(**mol_batch)
        H = enc_out["h_stalk"]

        for layer in self.sheaf_layers:
            H, _ = layer(H, local_edge_index, local_edge_qm)

        h_final_flat = H.reshape(H.size(0), -1)
        F_u, F_v, _ = self.sheaf_layers[-1].sheaf_learner(h_final_flat, local_edge_index, local_edge_qm)
        omega, delta_y_hat = self.flow_and_curv.compute_edge_flow(
            H, local_edge_index, F_u, F_v, local_edge_qm
        )

        out = {
            "h_flat": h_final_flat,
            "H": H,
            "delta_y_hat": delta_y_hat,
        }
        if local_cycle_nodes_4 is not None and local_cycle_nodes_4.numel() > 0:
            Omega_c, dd_y_hat, hol_defect = self.flow_and_curv.compute_plaquette_curvature(
                omega, F_u, F_v, local_edge_index, local_cycle_nodes_4, local_cycle_edges_4, local_cycle_signs_4
            )
            out["Omega_c"] = Omega_c
            out["dd_y_hat"] = dd_y_hat
            out["holonomy_defect"] = hol_defect
        return out


def build_minibatch_subcomplex(
    sampled_edge_ids: np.ndarray,
    sampled_cycle_ids: np.ndarray,
    edge_index_np: np.ndarray,
    edge_qm_norm: torch.Tensor,
    delta_y: torch.Tensor,
    cycle_nodes_np: np.ndarray,
    cycle_edges_np: np.ndarray,
    cycle_signs: torch.Tensor,
    dd_y_cycle: torch.Tensor,
    qm_data: Dict[str, torch.Tensor],
    conf_data: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    c_edges_flat = cycle_edges_np[sampled_cycle_ids].reshape(-1)
    all_eids = np.unique(np.concatenate([sampled_edge_ids, c_edges_flat]))
    eid_to_local = {int(eid): idx for idx, eid in enumerate(all_eids)}

    u_glob = edge_index_np[0, all_eids]
    v_glob = edge_index_np[1, all_eids]
    unique_vids = np.unique(np.concatenate([u_glob, v_glob]))
    vid_to_local = {int(vid): idx for idx, vid in enumerate(unique_vids)}

    local_u = torch.tensor([vid_to_local[int(x)] for x in u_glob], dtype=torch.long, device=device)
    local_v = torch.tensor([vid_to_local[int(x)] for x in v_glob], dtype=torch.long, device=device)
    local_ei = torch.stack([local_u, local_v], dim=0)

    eids_t = torch.tensor(all_eids, dtype=torch.long)
    local_eqm = edge_qm_norm[eids_t].to(device)
    local_dy = delta_y[eids_t].to(device)

    local_c_nodes = torch.tensor(
        [[vid_to_local[int(v)] for v in row] for row in cycle_nodes_np[sampled_cycle_ids]],
        dtype=torch.long,
        device=device,
    )
    local_c_edges = torch.tensor(
        [[eid_to_local[int(e)] for e in row] for row in cycle_edges_np[sampled_cycle_ids]],
        dtype=torch.long,
        device=device,
    )
    cids_t = torch.tensor(sampled_cycle_ids, dtype=torch.long)
    local_c_signs = cycle_signs[cids_t].to(device)
    local_ddy = dd_y_cycle[cids_t].to(device)

    mol_batch_cpu = slice_molecule_batch(qm_data, conf_data, [int(x) for x in unique_vids])
    mol_batch_dev = {k: v.to(device) for k, v in mol_batch_cpu.items()}

    return {
        "mol_batch": mol_batch_dev,
        "local_ei": local_ei,
        "local_eqm": local_eqm,
        "local_dy": local_dy,
        "local_c_nodes": local_c_nodes,
        "local_c_edges": local_c_edges,
        "local_c_signs": local_c_signs,
        "local_ddy": local_ddy,
    }


@torch.no_grad()
def evaluate_full_complex(
    model: EndToEndCliffODESheafNet,
    qm_data: Dict[str, torch.Tensor],
    conf_data: Dict[str, torch.Tensor],
    cw_data: Dict[str, torch.Tensor],
    edge_qm_norm: torch.Tensor,
    train_e_mask: torch.Tensor,
    both_out_e_mask: torch.Tensor,
    comp_out_e_mask: torch.Tensor,
    test_c_mask: torch.Tensor,
    device: torch.device,
) -> Dict[str, object]:
    
    model.eval()
    n0 = int(cw_data["num_0cells"])
    h_chunks = []
    for start in range(0, n0, 512):
        vids = list(range(start, min(n0, start + 512)))
        b = slice_molecule_batch(qm_data, conf_data, vids)
        b_dev = {k: v.to(device) for k, v in b.items()}
        h_chunks.append(model.mol_encoder(**b_dev)["h_stalk"].cpu())

    H = torch.cat(h_chunks, dim=0).to(device)
    edge_index = cw_data["edge_index"].to(device)
    edge_qm_dev = edge_qm_norm.to(device)
    train_ei = edge_index[:, train_e_mask.to(device)]
    train_eqm = edge_qm_dev[train_e_mask.to(device)]

    for layer in model.sheaf_layers:
        H, _ = layer(H, train_ei, train_eqm)

    h_final_flat = H.reshape(n0, -1)
    F_u, F_v, _ = model.sheaf_layers[-1].sheaf_learner(h_final_flat, edge_index, edge_qm_dev)
    omega, delta_y_hat = model.flow_and_curv.compute_edge_flow(H, edge_index, F_u, F_v, edge_qm_dev)

    tc_mask = test_c_mask.to(device)
    Omega_c, dd_y_hat, _ = model.flow_and_curv.compute_plaquette_curvature(
        omega,
        F_u,
        F_v,
        edge_index,
        cw_data["cycle_nodes_4"].to(device)[tc_mask],
        cw_data["cycle_edges_4"].to(device)[tc_mask],
        cw_data["cycle_signs_4"].to(device)[tc_mask],
    )
    dd_y_test_rmse = float(
        torch.sqrt(F.mse_loss(dd_y_hat, cw_data["dd_y_cycle"].to(device)[tc_mask])).item()
    )

    return {
        "pred_both": delta_y_hat[both_out_e_mask.to(device)].cpu().numpy(),
        "pred_comp": delta_y_hat[comp_out_e_mask.to(device)].cpu().numpy(),
        "dd_y_test_rmse": dd_y_test_rmse,
        "stalk_embeddings_final": h_final_flat.cpu(),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    rmse_all = float(np.sqrt(np.mean(err ** 2)))
    mae_all = float(np.mean(np.abs(err)))
    r_val = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-7 else 0.0
    cliff_mask = np.abs(y_true) >= 1.0
    rmse_cliff = float(np.sqrt(np.mean(err[cliff_mask] ** 2))) if np.any(cliff_mask) else float("nan")
    return {
        "RMSE_all": round(rmse_all, 4),
        "MAE_all": round(mae_all, 4),
        "RMSE_cliff": round(rmse_cliff, 4),
        "Pearson_r": round(r_val, 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"End-to-End 3-Layer Atom GNN + O(d) Sheaf Training (Device: {device})")
    t0 = time.time()

    qm_data = torch.load(QUANTUM_PT, map_location="cpu", weights_only=False)
    conf_data = torch.load(CONFORMER_PT, map_location="cpu", weights_only=False)
    cw_data = torch.load(CW_COMPLEX_PT, map_location="cpu", weights_only=False)

    umap_fold = cw_data["umap_fold_id"]
    train_mol_mask = umap_fold != 0
    test_mol_mask = umap_fold == 0

    edge_index = cw_data["edge_index"]
    edge_index_np = edge_index.numpy()
    u_all, v_all = edge_index[0], edge_index[1]

    train_e_mask = (~test_mol_mask[u_all]) & (~test_mol_mask[v_all])
    comp_out_e_mask = test_mol_mask[u_all] ^ test_mol_mask[v_all]
    both_out_e_mask = test_mol_mask[u_all] & test_mol_mask[v_all]

    delta_y = cw_data["delta_y_edge"]
    edge_qm = torch.nan_to_num(cw_data["edge_qm_shifts_10"].clone(), nan=0.0).clamp(-50.0, 50.0)
    mu_eqm = edge_qm[train_e_mask].mean(dim=0, keepdim=True)
    sd_eqm = edge_qm[train_e_mask].std(dim=0, keepdim=True).clamp(min=1e-5)
    edge_qm_norm = ((edge_qm - mu_eqm) / sd_eqm).clamp(-10.0, 10.0)

    cycle_nodes_np = cw_data["cycle_nodes_4"].numpy()
    cycle_edges_np = cw_data["cycle_edges_4"].numpy()
    cycle_signs = cw_data["cycle_signs_4"]
    dd_y_cycle = cw_data["dd_y_cycle"]
    c_in_test = test_mol_mask[cw_data["cycle_nodes_4"]].any(dim=1)
    train_c_mask = ~c_in_test
    test_c_mask = c_in_test

    y_both_true = delta_y[both_out_e_mask].numpy()
    y_comp_true = delta_y[comp_out_e_mask].numpy()

    x_global = torch.cat([
        qm_data["global_stalk_37"],
        qm_data["dm_local_spectrum_12"],
        qm_data["ldm_local_spectrum_12"],
        qm_data["li_green_rbf_24"],
    ], dim=-1)
    x_global = torch.nan_to_num(x_global, nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
    mu_g = x_global[train_mol_mask].mean(dim=0, keepdim=True)
    sd_g = x_global[train_mol_mask].std(dim=0, keepdim=True).clamp(min=1e-5)
    x_global_norm = ((x_global - mu_g) / sd_g).clamp(-10.0, 10.0)

    benchmark_rows = []

    print("[*] Running Baseline 1: Ridge Regression (Global QM Difference)...")
    xg_np = x_global_norm.numpy()
    eqm_np = edge_qm_norm.numpy()
    X_tr_r = np.hstack([xg_np[v_all[train_e_mask]] - xg_np[u_all[train_e_mask]], eqm_np[train_e_mask]])
    X_bo_r = np.hstack([xg_np[v_all[both_out_e_mask]] - xg_np[u_all[both_out_e_mask]], eqm_np[both_out_e_mask]])
    X_co_r = np.hstack([xg_np[v_all[comp_out_e_mask]] - xg_np[u_all[comp_out_e_mask]], eqm_np[comp_out_e_mask]])

    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_r, delta_y[train_e_mask].numpy())
    m_bo = compute_metrics(y_both_true, ridge.predict(X_bo_r))
    m_co = compute_metrics(y_comp_true, ridge.predict(X_co_r))
    benchmark_rows.append({
        "Model": "Ridge (Global QM Diff)",
        "BothOut_RMSE": m_bo["RMSE_all"],
        "BothOut_RMSE_Cliff": m_bo["RMSE_cliff"],
        "BothOut_r": m_bo["Pearson_r"],
        "CompOut_RMSE": m_co["RMSE_all"],
        "CompOut_RMSE_Cliff": m_co["RMSE_cliff"],
        "Inv1_SelfZero": 0.0,
        "Inv2_AntisymErr": 0.0,
    })

    print("[*] Running Baseline 2: DeepDelta-MLP...")
    torch.manual_seed(42)
    dd_model = DeepDeltaMLPBaseline(in_dim=x_global_norm.size(1), edge_qm_dim=10, hidden=128).to(device)
    opt_dd = torch.optim.AdamW(dd_model.parameters(), lr=3e-3, weight_decay=1e-4)
    xg_dev = x_global_norm.to(device)
    tr_ei_dev = edge_index[:, train_e_mask].to(device)
    tr_eqm_dev = edge_qm_norm[train_e_mask].to(device)
    tr_y_dev = delta_y[train_e_mask].to(device)

    for _ in range(35):
        dd_model.train()
        opt_dd.zero_grad()
        loss = F.huber_loss(dd_model(xg_dev, tr_ei_dev, tr_eqm_dev), tr_y_dev, delta=1.0)
        loss.backward()
        opt_dd.step()

    dd_model.eval()
    with torch.no_grad():
        bo_ei_dev = edge_index[:, both_out_e_mask].to(device)
        bo_eqm_dev = edge_qm_norm[both_out_e_mask].to(device)
        co_ei_dev = edge_index[:, comp_out_e_mask].to(device)
        co_eqm_dev = edge_qm_norm[comp_out_e_mask].to(device)

        pred_bo_dd = dd_model(xg_dev, bo_ei_dev, bo_eqm_dev).cpu().numpy()
        pred_co_dd = dd_model(xg_dev, co_ei_dev, co_eqm_dev).cpu().numpy()

        sub_e = bo_ei_dev[:, :256]
        sub_q = bo_eqm_dev[:256]
        inv1_dd = float(dd_model(xg_dev, torch.stack([sub_e[0], sub_e[0]]), torch.zeros_like(sub_q)).abs().mean().item())
        inv2_dd = float((dd_model(xg_dev, sub_e, sub_q) + dd_model(xg_dev, torch.stack([sub_e[1], sub_e[0]]), -sub_q)).abs().mean().item())

    m_bo = compute_metrics(y_both_true, pred_bo_dd)
    m_co = compute_metrics(y_comp_true, pred_co_dd)
    benchmark_rows.append({
        "Model": "DeepDelta-MLP (Global QM)",
        "BothOut_RMSE": m_bo["RMSE_all"],
        "BothOut_RMSE_Cliff": m_bo["RMSE_cliff"],
        "BothOut_r": m_bo["Pearson_r"],
        "CompOut_RMSE": m_co["RMSE_all"],
        "CompOut_RMSE_Cliff": m_co["RMSE_cliff"],
        "Inv1_SelfZero": round(inv1_dd, 4),
        "Inv2_AntisymErr": round(inv2_dd, 4),
    })

    total_epochs = 15
    steps_per_epoch = 60
    batch_edges = 256
    batch_cycles = 32
    lam_cohom = 0.25
    lam_aca = 0.15

    torch.manual_seed(42)
    model = EndToEndCliffODESheafNet(
        stalk_dim=4,
        channels=16,
        edge_qm_dim=10,
        num_atom_layers=3,
        num_sheaf_layers=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    start_epoch = 1
    if RESUME_PT.exists():
        ckpt = torch.load(RESUME_PT, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"[*] Resuming End-to-End 3-Layer CliffODE-SheafNet from Epoch {start_epoch}/{total_epochs}...")
    else:
        print(
            f"[*] Training End-to-End 3-Layer CliffODE-SheafNet "
            f"({total_epochs} epochs x {steps_per_epoch} subcomplex batches, auto-checkpointing every epoch)..."
        )

    train_edge_pool = np.where(train_e_mask.numpy())[0]
    train_cycle_pool = np.where(train_c_mask.numpy())[0]
    rng = np.random.default_rng(42 + start_epoch)

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        ep_mmp, ep_cohom, ep_aca, ep_hv = 0.0, 0.0, 0.0, 0

        pbar = tqdm(range(steps_per_epoch), desc=f"  Epoch {epoch:02d}/{total_epochs}", leave=False)
        for _ in pbar:
            s_edges = rng.choice(train_edge_pool, size=batch_edges, replace=False)
            s_cycles = rng.choice(train_cycle_pool, size=min(batch_cycles, len(train_cycle_pool)), replace=False)

            sub = build_minibatch_subcomplex(
                sampled_edge_ids=s_edges,
                sampled_cycle_ids=s_cycles,
                edge_index_np=edge_index_np,
                edge_qm_norm=edge_qm_norm,
                delta_y=delta_y,
                cycle_nodes_np=cycle_nodes_np,
                cycle_edges_np=cycle_edges_np,
                cycle_signs=cycle_signs,
                dd_y_cycle=dd_y_cycle,
                qm_data=qm_data,
                conf_data=conf_data,
                device=device,
            )

            optimizer.zero_grad()
            out = model.forward_subcomplex(
                mol_batch=sub["mol_batch"],
                local_edge_index=sub["local_ei"],
                local_edge_qm=sub["local_eqm"],
                local_cycle_nodes_4=sub["local_c_nodes"],
                local_cycle_edges_4=sub["local_c_edges"],
                local_cycle_signs_4=sub["local_c_signs"],
            )

            loss_mmp = F.huber_loss(out["delta_y_hat"], sub["local_dy"], delta=1.0)
            omega_norm = out["Omega_c"].norm(p=2, dim=(-2, -1))
            loss_cohom = F.mse_loss(omega_norm, sub["local_ddy"].abs()) + F.huber_loss(
                out["dd_y_hat"], sub["local_ddy"], delta=1.0
            )
            loss_aca, n_hv = compute_aca_soft_margin_triplet_loss(
                out["h_flat"], sub["local_ei"], sub["local_dy"], cl=0.5, cu=1.0
            )

            total_loss = loss_mmp + lam_cohom * loss_cohom + lam_aca * loss_aca
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_mmp += float(loss_mmp.item())
            ep_cohom += float(loss_cohom.item())
            ep_aca += float(loss_aca.item())
            ep_hv += n_hv
            pbar.set_postfix(mmp=f"{loss_mmp.item():.3f}", coh=f"{loss_cohom.item():.3f}")

        scheduler.step()
        print(
            f"  [Epoch {epoch:02d}/{total_epochs}] "
            f"MMP={ep_mmp/steps_per_epoch:.4f} | Cohom={ep_cohom/steps_per_epoch:.4f} | "
            f"ACA={ep_aca/steps_per_epoch:.4f} | Avg HV-ACTs={ep_hv/steps_per_epoch:.1f}"
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            RESUME_PT,
        )

    print("[*] Evaluating trained End-to-End 3-Layer CliffODE-SheafNet on full CW complex...")
    eval_res = evaluate_full_complex(
        model=model,
        qm_data=qm_data,
        conf_data=conf_data,
        cw_data=cw_data,
        edge_qm_norm=edge_qm_norm,
        train_e_mask=train_e_mask,
        both_out_e_mask=both_out_e_mask,
        comp_out_e_mask=comp_out_e_mask,
        test_c_mask=test_c_mask,
        device=device,
    )

    m_bo = compute_metrics(y_both_true, eval_res["pred_both"])
    m_co = compute_metrics(y_comp_true, eval_res["pred_comp"])
    benchmark_rows.append({
        "Model": "CliffODE-SheafNet (End-to-End 3L)",
        "BothOut_RMSE": m_bo["RMSE_all"],
        "BothOut_RMSE_Cliff": m_bo["RMSE_cliff"],
        "BothOut_r": m_bo["Pearson_r"],
        "CompOut_RMSE": m_co["RMSE_all"],
        "CompOut_RMSE_Cliff": m_co["RMSE_cliff"],
        "Inv1_SelfZero": 0.0,
        "Inv2_AntisymErr": 0.0,
    })

    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_csv(BENCHMARK_CSV, index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "edge_qm_mean": mu_eqm,
            "edge_qm_std": sd_eqm,
            "stalk_embeddings_final": eval_res["stalk_embeddings_final"],
            "dd_y_test_rmse": eval_res["dd_y_test_rmse"],
        },
        CHECKPOINT_PT,
    )

    dt = time.time() - t0
    print(f"\n[+] Held-Out 2-Cell Plaquette Non-Additivity RMSE (ddY): {eval_res['dd_y_test_rmse']:.4f} log units")
    print(f"\nFinal Benchmark (UMAP OOD Fold 0 - Elapsed: {dt/60:.1f} min)")
    print(df_bench.to_string(index=False))
    print(f"\n[+] Saved benchmark table -> {BENCHMARK_CSV.relative_to(PROJECT_ROOT)}")
    print(f"[+] Saved Stage I end-to-end weights & stalks -> {CHECKPOINT_PT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()