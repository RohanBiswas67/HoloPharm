import importlib.util
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import pearsonr
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERTICES_PARQUET = PROJECT_ROOT / "data" / "curated" / "active_0cells_molecules.parquet"
QUANTUM_PT = PROJECT_ROOT / "data" / "features" / "quantum_stalk_tensors.pt"
CONFORMER_PT = PROJECT_ROOT / "data" / "features" / "conformer_geometry.pt"
CW_COMPLEX_PT = PROJECT_ROOT / "data" / "topology" / "cw_complex_data.pt"
BENCHMARK_CSV = PROJECT_ROOT / "results" / "stage1_sheaf_benchmark.csv"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


enc_mod = _load_module("bilipschitz_enc", "src/models/08_bilipschitz_encoder.py")
BiLipschitzMolecularEncoder = enc_mod.BiLipschitzMolecularEncoder
slice_molecule_batch = enc_mod.slice_molecule_batch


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


def upsert_benchmark_row(row: Dict[str, object]) -> None:
    BENCHMARK_CSV.parent.mkdir(parents=True, exist_ok=True)
    if BENCHMARK_CSV.exists():
        df = pd.read_csv(BENCHMARK_CSV)
        df = df[df["Model"] != row["Model"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(BENCHMARK_CSV, index=False)


class StandardGINBaseline(nn.Module):
    def __init__(self, atom_in_dim: int = 14, hidden_dim: int = 64, edge_qm_dim: int = 10) -> None:
        super().__init__()
        self.atom_enc = nn.Linear(atom_in_dim, hidden_dim)
        self.eps1 = nn.Parameter(torch.zeros(1))
        self.mlp1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.eps2 = nn.Parameter(torch.zeros(1))
        self.mlp2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.pair_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_qm_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def encode_mols(self, mol_batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        edge_src, edge_dst, _, _ = BiLipschitzMolecularEncoder.build_batched_directed_edges(
            mol_batch["node_ptr"], mol_batch["bond_ptr"], mol_batch["bond_u"], mol_batch["bond_v"], mol_batch["x_bonds"]
        )
        h = F.relu(self.atom_enc(mol_batch["x_atoms"]))
        for eps, mlp in [(self.eps1, self.mlp1), (self.eps2, self.mlp2)]:
            agg = torch.zeros_like(h)
            if edge_src.numel() > 0:
                agg.index_add_(0, edge_dst, h[edge_src])
            h = mlp((1.0 + eps) * h + agg)

        node_ptr = mol_batch["node_ptr"]
        B = node_ptr.numel() - 1
        out = torch.zeros((B, h.size(-1)), device=h.device, dtype=h.dtype)
        for b in range(B):
            s, e = int(node_ptr[b].item()), int(node_ptr[b + 1].item())
            if e > s:
                out[b] = h[s:e].sum(dim=0) / 20.0
        return out

    def predict_edges(self, h_mol: torch.Tensor, edge_index: torch.Tensor, edge_qm: torch.Tensor) -> torch.Tensor:
        u, v = edge_index[0], edge_index[1]
        return self.pair_head(torch.cat([h_mol[u], h_mol[v], edge_qm], dim=-1)).squeeze(-1)


class ACGCNBaseline(nn.Module):
    def __init__(self, atom_in_dim: int = 14, hidden_dim: int = 64, edge_qm_dim: int = 10) -> None:
        super().__init__()
        self.gcn1 = nn.Linear(atom_in_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.weight_gate = nn.Linear(hidden_dim, 1)
        self.pair_head = nn.Sequential(
            nn.Linear(4 * hidden_dim + edge_qm_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def encode_mols(self, mol_batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        edge_src, edge_dst, _, deg_inv_sqrt = BiLipschitzMolecularEncoder.build_batched_directed_edges(
            mol_batch["node_ptr"], mol_batch["bond_ptr"], mol_batch["bond_u"], mol_batch["bond_v"], mol_batch["x_bonds"]
        )
        h = mol_batch["x_atoms"]
        for lin, norm in [(self.gcn1, self.norm1), (self.gcn2, self.norm2)]:
            h_lin = lin(h)
            agg = h_lin.clone()
            if edge_src.numel() > 0:
                w = (deg_inv_sqrt[edge_src] * deg_inv_sqrt[edge_dst]).unsqueeze(-1)
                agg.index_add_(0, edge_dst, h_lin[edge_src] * w)
            h = F.relu(norm(agg))

        w_atom = torch.sigmoid(self.weight_gate(h))
        node_ptr = mol_batch["node_ptr"]
        B = node_ptr.numel() - 1
        out = torch.zeros((B, 2 * h.size(-1)), device=h.device, dtype=h.dtype)
        for b in range(B):
            s, e = int(node_ptr[b].item()), int(node_ptr[b + 1].item())
            if e > s:
                h_sub = h[s:e]
                w_sum = (h_sub * w_atom[s:e]).sum(dim=0) / 10.0
                h_max = h_sub.max(dim=0).values
                out[b] = torch.cat([w_sum, h_max], dim=-1)
        return out

    def predict_edges(self, h_mol: torch.Tensor, edge_index: torch.Tensor, edge_qm: torch.Tensor) -> torch.Tensor:
        u, v = edge_index[0], edge_index[1]
        return self.pair_head(torch.cat([h_mol[u], h_mol[v], edge_qm], dim=-1)).squeeze(-1)


class CliffODENoSheafAblation(nn.Module):
    def __init__(self, edge_qm_dim: int = 10) -> None:
        super().__init__()
        self.flat_dim = 64
        self.mol_encoder = BiLipschitzMolecularEncoder(
            atom_in_dim=14, bond_in_dim=4, global_in_dim=85,
            hidden_dim=64, num_layers=3, fsw_dim=64, stalk_dim=4, out_channels=16,
        )
        self.w_odd_diff = nn.Linear(self.flat_dim, self.flat_dim, bias=False)
        self.w_odd_qm = nn.Linear(edge_qm_dim, self.flat_dim, bias=False)
        self.w_even_gate = nn.Linear(self.flat_dim, self.flat_dim, bias=True)
        self.readout = nn.Linear(self.flat_dim, 1, bias=False)

    def encode_mols(self, mol_batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.mol_encoder(**mol_batch)["h_flat"]

    def predict_edges(self, h_mol: torch.Tensor, edge_index: torch.Tensor, edge_qm: torch.Tensor) -> torch.Tensor:
        u, v = edge_index[0], edge_index[1]
        diff = h_mol[v] - h_mol[u]
        s_sum = h_mol[u] + h_mol[v]
        omega = diff + torch.tanh(self.w_odd_diff(diff) + self.w_odd_qm(edge_qm)) * torch.sigmoid(self.w_even_gate(s_sum))
        return self.readout(omega).squeeze(-1)


def train_and_eval_gnn_baseline(
    model_name: str,
    model: nn.Module,
    qm_data: Dict[str, torch.Tensor],
    conf_data: Dict[str, torch.Tensor],
    cw_data: Dict[str, torch.Tensor],
    edge_qm_norm: torch.Tensor,
    train_e_mask: torch.Tensor,
    both_out_e_mask: torch.Tensor,
    comp_out_e_mask: torch.Tensor,
    device: torch.device,
    epochs: int = 10,
    steps_per_epoch: int = 50,
    batch_edges: int = 256,
) -> Dict[str, object]:
    print(f"\n[*] Training {model_name} ({epochs} epochs x {steps_per_epoch} mini-batches)...")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    edge_index_np = cw_data["edge_index"].numpy()
    delta_y = cw_data["delta_y_edge"]
    train_pool = np.where(train_e_mask.numpy())[0]
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in tqdm(range(steps_per_epoch), desc=f"  {model_name} Ep {ep:02d}/{epochs}", leave=False):
            eids = rng.choice(train_pool, size=batch_edges, replace=False)
            u_g, v_g = edge_index_np[0, eids], edge_index_np[1, eids]
            uniq_v = np.unique(np.concatenate([u_g, v_g]))
            v2l = {int(v): i for i, v in enumerate(uniq_v)}
            loc_ei = torch.tensor([[v2l[int(x)] for x in u_g], [v2l[int(x)] for x in v_g]], dtype=torch.long, device=device)

            eids_t = torch.tensor(eids, dtype=torch.long)
            loc_eqm = edge_qm_norm[eids_t].to(device)
            loc_dy = delta_y[eids_t].to(device)

            mb = {k: v.to(device) for k, v in slice_molecule_batch(qm_data, conf_data, [int(x) for x in uniq_v]).items()}
            optimizer.zero_grad()
            h_mol = model.encode_mols(mb)
            pred = model.predict_edges(h_mol, loc_ei, loc_eqm)
            loss = F.huber_loss(pred, loc_dy, delta=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
        scheduler.step()
        if ep in (1, epochs // 2, epochs):
            print(f"    Epoch {ep:02d}/{epochs} | Huber Loss = {ep_loss / steps_per_epoch:.4f}")

    model.eval()
    n0 = int(cw_data["num_0cells"])
    h_chunks = []
    with torch.no_grad():
        for start in range(0, n0, 512):
            vids = list(range(start, min(n0, start + 512)))
            mb = {k: v.to(device) for k, v in slice_molecule_batch(qm_data, conf_data, vids).items()}
            h_chunks.append(model.encode_mols(mb).cpu())
        h_all = torch.cat(h_chunks, dim=0).to(device)

        ei_bo = cw_data["edge_index"][:, both_out_e_mask].to(device)
        eqm_bo = edge_qm_norm[both_out_e_mask].to(device)
        ei_co = cw_data["edge_index"][:, comp_out_e_mask].to(device)
        eqm_co = edge_qm_norm[comp_out_e_mask].to(device)

        pred_bo = model.predict_edges(h_all, ei_bo, eqm_bo).cpu().numpy()
        pred_co = model.predict_edges(h_all, ei_co, eqm_co).cpu().numpy()

        sub_e = ei_bo[:, :256]
        sub_q = eqm_bo[:256]
        inv1 = float(model.predict_edges(h_all, torch.stack([sub_e[0], sub_e[0]]), torch.zeros_like(sub_q)).abs().mean().item())
        inv2 = float((model.predict_edges(h_all, sub_e, sub_q) + model.predict_edges(h_all, torch.stack([sub_e[1], sub_e[0]]), -sub_q)).abs().mean().item())

    m_bo = compute_metrics(delta_y[both_out_e_mask].numpy(), pred_bo)
    m_co = compute_metrics(delta_y[comp_out_e_mask].numpy(), pred_co)
    row = {
        "Model": model_name,
        "BothOut_RMSE": m_bo["RMSE_all"],
        "BothOut_RMSE_Cliff": m_bo["RMSE_cliff"],
        "BothOut_r": m_bo["Pearson_r"],
        "CompOut_RMSE": m_co["RMSE_all"],
        "CompOut_RMSE_Cliff": m_co["RMSE_cliff"],
        "Inv1_SelfZero": round(inv1, 4),
        "Inv2_AntisymErr": round(inv2, 4),
    }
    upsert_benchmark_row(row)
    print(f"[+] Completed {model_name}: BothOut_RMSE={row['BothOut_RMSE']}, BothOut_r={row['BothOut_r']}, Inv1={row['Inv1_SelfZero']}")
    return row


def run_ecfp4_gbt_baseline(
    cw_data: Dict[str, torch.Tensor],
    edge_qm_norm: torch.Tensor,
    train_e_mask: torch.Tensor,
    both_out_e_mask: torch.Tensor,
    comp_out_e_mask: torch.Tensor,
) -> None:
    print("\n[*] Running Baseline: ECFP4 (512-bit) + XGBoost/HistGBT...")
    df_v = pd.read_parquet(VERTICES_PARQUET, columns=["vertex_id", "clean_smiles"]).sort_values("vertex_id")
    n0 = len(df_v)
    fp_mat = np.zeros((n0, 512), dtype=np.int8)
    for idx, smi in enumerate(df_v["clean_smiles"].tolist()):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=512)
            DataStructs.ConvertToNumpyArray(fp, fp_mat[idx])

    u_all = cw_data["edge_index"][0].numpy()
    v_all = cw_data["edge_index"][1].numpy()
    delta_y = cw_data["delta_y_edge"].numpy()
    eqm_np = edge_qm_norm.numpy()

    tr_m = train_e_mask.numpy()
    bo_m = both_out_e_mask.numpy()
    co_m = comp_out_e_mask.numpy()

    X_tr = np.hstack([(fp_mat[v_all[tr_m]] - fp_mat[u_all[tr_m]]).astype(np.float32), eqm_np[tr_m]])
    X_bo = np.hstack([(fp_mat[v_all[bo_m]] - fp_mat[u_all[bo_m]]).astype(np.float32), eqm_np[bo_m]])
    X_co = np.hstack([(fp_mat[v_all[co_m]] - fp_mat[u_all[co_m]]).astype(np.float32), eqm_np[co_m]])

    try:
        from xgboost import XGBRegressor
        model_name = "ECFP4 + XGBoost"
        reg = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, n_jobs=-1, random_state=42)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model_name = "ECFP4 + HistGBT"
        reg = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42)

    reg.fit(X_tr, delta_y[tr_m])
    pred_bo = reg.predict(X_bo)
    pred_co = reg.predict(X_co)

    X_self = np.zeros((256, X_bo.shape[1]), dtype=np.float32)
    inv1 = float(np.mean(np.abs(reg.predict(X_self))))
    inv2 = float(np.mean(np.abs(pred_bo[:256] + reg.predict(-X_bo[:256]))))

    m_bo = compute_metrics(delta_y[bo_m], pred_bo)
    m_co = compute_metrics(delta_y[co_m], pred_co)
    row = {
        "Model": model_name,
        "BothOut_RMSE": m_bo["RMSE_all"],
        "BothOut_RMSE_Cliff": m_bo["RMSE_cliff"],
        "BothOut_r": m_bo["Pearson_r"],
        "CompOut_RMSE": m_co["RMSE_all"],
        "CompOut_RMSE_Cliff": m_co["RMSE_cliff"],
        "Inv1_SelfZero": round(inv1, 4),
        "Inv2_AntisymErr": round(inv2, 4),
    }
    upsert_benchmark_row(row)
    print(f"[+] Completed {model_name}: BothOut_RMSE={row['BothOut_RMSE']}, BothOut_r={row['BothOut_r']}")


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Paper Baselines & No-Sheaf Ablation (Device: {device})")

    qm_data = torch.load(QUANTUM_PT, map_location="cpu", weights_only=False)
    conf_data = torch.load(CONFORMER_PT, map_location="cpu", weights_only=False)
    cw_data = torch.load(CW_COMPLEX_PT, map_location="cpu", weights_only=False)

    umap_fold = cw_data["umap_fold_id"]
    test_mol_mask = umap_fold == 0
    u_all, v_all = cw_data["edge_index"][0], cw_data["edge_index"][1]

    train_e_mask = (~test_mol_mask[u_all]) & (~test_mol_mask[v_all])
    comp_out_e_mask = test_mol_mask[u_all] ^ test_mol_mask[v_all]
    both_out_e_mask = test_mol_mask[u_all] & test_mol_mask[v_all]

    edge_qm = torch.nan_to_num(cw_data["edge_qm_shifts_10"].clone(), nan=0.0).clamp(-50.0, 50.0)
    mu_eqm = edge_qm[train_e_mask].mean(dim=0, keepdim=True)
    sd_eqm = edge_qm[train_e_mask].std(dim=0, keepdim=True).clamp(min=1e-5)
    edge_qm_norm = ((edge_qm - mu_eqm) / sd_eqm).clamp(-10.0, 10.0)

    run_ecfp4_gbt_baseline(cw_data, edge_qm_norm, train_e_mask, both_out_e_mask, comp_out_e_mask)

    torch.manual_seed(42)
    train_and_eval_gnn_baseline(
        "Standard GIN (2L SumPool)", StandardGINBaseline(),
        qm_data, conf_data, cw_data, edge_qm_norm,
        train_e_mask, both_out_e_mask, comp_out_e_mask, device, epochs=10, steps_per_epoch=50,
    )

    torch.manual_seed(42)
    train_and_eval_gnn_baseline(
        "ACGCN-mmp (Park 2022)", ACGCNBaseline(),
        qm_data, conf_data, cw_data, edge_qm_norm,
        train_e_mask, both_out_e_mask, comp_out_e_mask, device, epochs=10, steps_per_epoch=50,
    )

    torch.manual_seed(42)
    train_and_eval_gnn_baseline(
        "CliffODE-NoSheaf (Ablation)", CliffODENoSheafAblation(),
        qm_data, conf_data, cw_data, edge_qm_norm,
        train_e_mask, both_out_e_mask, comp_out_e_mask, device, epochs=10, steps_per_epoch=50,
    )

    df_final = pd.read_csv(BENCHMARK_CSV).sort_values("BothOut_RMSE").reset_index(drop=True)
    df_final.to_csv(BENCHMARK_CSV, index=False)
    print(f"\nComplete Stage I Benchmark Table (Elapsed: {(time.time()-t0)/60:.1f} min)")
    print(df_final.to_string(index=False))


if __name__ == "__main__":
    main()