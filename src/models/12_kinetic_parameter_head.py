import copy
import importlib.util
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from scipy.stats import pearsonr
from sklearn.cluster import AgglomerativeClustering

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KINETICS_PARQUET = PROJECT_ROOT / "data" / "curated" / "cyp_kinetics_params.parquet"
QUANTUM_PT = PROJECT_ROOT / "data" / "features" / "quantum_stalk_tensors.pt"
CONFORMER_PT = PROJECT_ROOT / "data" / "features" / "conformer_geometry.pt"
CW_COMPLEX_PT = PROJECT_ROOT / "data" / "topology" / "cw_complex_data.pt"
STAGE1_CKPT = PROJECT_ROOT / "checkpoints" / "stage1_sheaf.pt"
STAGE2_CKPT = PROJECT_ROOT / "checkpoints" / "stage2_kinetics.pt"
BENCHMARK_CSV = PROJECT_ROOT / "results" / "stage2_cyp_kinetics_benchmark.csv"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


enc_mod = _load_module("bilipschitz_enc", "src/models/08_bilipschitz_encoder.py")
cur_mod = _load_module("cyp_cur", "src/curation/11_curate_cyp_kinetics.py")
kin_mod = _load_module("cyp_head", "src/models/cyp_kinetics_head.py")

BiLipschitzMolecularEncoder = enc_mod.BiLipschitzMolecularEncoder
slice_molecule_batch = enc_mod.slice_molecule_batch
CYPGEM_SMARTS_41 = cur_mod.CYPGEM_SMARTS_41
CYP450KineticsHead = kin_mod.CYP450KineticsHead
ISOFORMS = kin_mod.ISOFORMS


def compute_per_atom_smarts_41(smiles_list: List[str], expected_counts: List[int]) -> torch.Tensor:
    compiled = [Chem.MolFromSmarts(sma) for _, sma in CYPGEM_SMARTS_41]
    mats = []
    for smi, n_exp in zip(smiles_list, expected_counts):
        mat = np.zeros((n_exp, len(compiled)), dtype=np.float32)
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            for k, pat in enumerate(compiled):
                if pat is None:
                    continue
                for match in mol.GetSubstructMatches(pat):
                    for a_idx in match:
                        if a_idx < n_exp:
                            mat[a_idx, k] = 1.0
        mats.append(mat)
    return torch.tensor(np.vstack(mats), dtype=torch.float32)


def compute_gmfe_and_2fold(y_true_pki: np.ndarray, y_pred_pki: np.ndarray) -> Tuple[float, float]:
    abs_log_err = np.abs(y_pred_pki - y_true_pki)
    gmfe = float(np.power(10.0, np.mean(abs_log_err)))
    pct_2fold = float(100.0 * np.mean(abs_log_err <= np.log10(2.0)))
    return gmfe, pct_2fold


def masked_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = F.huber_loss(pred, target, reduction="none", delta=1.0)
    return (diff * mask).sum() / mask.sum().clamp(min=1.0)


def manifold_mixup_loss(
    head: CYP450KineticsHead,
    z_inh: torch.Tensor,
    y_pki: torch.Tensor,
    y_mask: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    if z_inh.size(0) < 4:
        return torch.tensor(0.0, device=z_inh.device)

    z_norm = F.normalize(z_inh.detach(), p=2, dim=-1)
    sim_mat = z_norm @ z_norm.T
    sim_mat.fill_diagonal_(-1.0)
    partner_idx = sim_mat.argmax(dim=1)

    lam = float(rng.beta(0.4, 0.4))
    z_mix = lam * z_inh + (1.0 - lam) * z_inh[partner_idx]
    y_mix = lam * y_pki + (1.0 - lam) * y_pki[partner_idx]
    m_mix = y_mask * y_mask[partner_idx]

    if m_mix.sum() < 1.0:
        return torch.tensor(0.0, device=z_inh.device)
    pred_mix = head.decode_from_inh_latent(z_mix)["pKi"]
    return masked_huber_loss(pred_mix, y_mix, m_mix)


@torch.no_grad()
def extract_stage1_atom_and_stalk_features(
    df_cyp: pd.DataFrame,
    qm_data: Dict[str, torch.Tensor],
    conf_data: Dict[str, torch.Tensor],
    ckpt_s1: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    encoder = BiLipschitzMolecularEncoder(
        atom_in_dim=14, bond_in_dim=4, global_in_dim=85,
        hidden_dim=64, num_layers=3, fsw_dim=64, stalk_dim=4, out_channels=16,
    ).to(device)
    enc_state = {
        k.replace("mol_encoder.", ""): v
        for k, v in ckpt_s1["model_state_dict"].items()
        if k.startswith("mol_encoder.")
    }
    encoder.load_state_dict(enc_state, strict=True)
    encoder.eval()

    vids = df_cyp["vertex_id"].tolist()
    smiles = df_cyp["clean_smiles"].tolist()
    stalks_all = ckpt_s1["stalk_embeddings_final"][torch.tensor(vids, dtype=torch.long)]

    atom_emb_list, atom_counts = [], []
    for start in range(0, len(vids), 512):
        sub_vids = vids[start : start + 512]
        mb = {k: v.to(device) for k, v in slice_molecule_batch(qm_data, conf_data, sub_vids).items()}
        out = encoder(**mb)
        atom_emb_list.append(out["atom_embeddings"].cpu())
        atom_counts.extend((mb["node_ptr"][1:] - mb["node_ptr"][:-1]).cpu().tolist())

    atom_emb_all = torch.cat(atom_emb_list, dim=0)
    node_ptr_all = torch.zeros(len(vids) + 1, dtype=torch.long)
    node_ptr_all[1:] = torch.cumsum(torch.tensor(atom_counts, dtype=torch.long), dim=0)
    atom_smarts_all = compute_per_atom_smarts_41(smiles, atom_counts)
    return atom_emb_all, atom_smarts_all, node_ptr_all, stalks_all


def slice_cached_batch(
    indices: np.ndarray,
    atom_emb_all: torch.Tensor,
    atom_smarts_all: torch.Tensor,
    node_ptr_all: torch.Tensor,
    stalks_all: torch.Tensor,
    physchem_all: torch.Tensor,
    y_pki_all: torch.Tensor,
    y_mask_all: torch.Tensor,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    a_list, s_list, counts = [], [], []
    for idx in indices:
        n0, n1 = int(node_ptr_all[idx].item()), int(node_ptr_all[idx + 1].item())
        a_list.append(atom_emb_all[n0:n1])
        s_list.append(atom_smarts_all[n0:n1])
        counts.append(n1 - n0)

    ptr = torch.zeros(len(indices) + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.long), dim=0)
    idx_t = torch.tensor(indices, dtype=torch.long)
    return {
        "atom_emb": torch.cat(a_list, dim=0).to(device),
        "atom_smarts": torch.cat(s_list, dim=0).to(device),
        "node_ptr": ptr.to(device),
        "h_stalk": stalks_all[idx_t].to(device),
        "x_physchem": physchem_all[idx_t].to(device),
        "y_pki": y_pki_all[idx_t].to(device),
        "y_mask": y_mask_all[idx_t].to(device),
    }


@torch.no_grad()
def evaluate_loss_and_preds(
    head: CYP450KineticsHead,
    indices: np.ndarray,
    atom_emb_all: torch.Tensor,
    atom_smarts_all: torch.Tensor,
    node_ptr_all: torch.Tensor,
    stalks_norm: torch.Tensor,
    x_phys_norm: torch.Tensor,
    y_pki_all: torch.Tensor,
    y_mask_all: torch.Tensor,
    device: torch.device,
) -> Tuple[float, np.ndarray]:
    head.eval()
    preds_list = []
    tot_loss, tot_weight = 0.0, 0.0
    for start in range(0, len(indices), 256):
        b_idx = indices[start : start + 256]
        b = slice_cached_batch(
            b_idx, atom_emb_all, atom_smarts_all, node_ptr_all,
            stalks_norm, x_phys_norm, y_pki_all, y_mask_all, device
        )
        out = head(b["atom_emb"], b["atom_smarts"], b["node_ptr"], b["h_stalk"], b["x_physchem"])
        w = float(b["y_mask"].sum().item())
        if w > 0:
            tot_loss += float(masked_huber_loss(out["pKi"], b["y_pki"], b["y_mask"]).item()) * w
            tot_weight += w
        preds_list.append(out["pKi"].cpu().numpy())
    return tot_loss / max(tot_weight, 1.0), np.vstack(preds_list)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage II CYP450 Kinetics (Balanced 80/20 OOD + Early Stopping, Device: {device})")

    df_kin = pd.read_parquet(KINETICS_PARQUET)
    df_cyp = df_kin[df_kin["vertex_id"] >= 0].reset_index(drop=True)
    print(f"[*] Loaded {len(df_cyp):,} Stage-I-linked CYP450 molecules across 5 isoforms.")

    qm_data = torch.load(QUANTUM_PT, map_location="cpu", weights_only=False)
    conf_data = torch.load(CONFORMER_PT, map_location="cpu", weights_only=False)
    cw_data = torch.load(CW_COMPLEX_PT, map_location="cpu", weights_only=False)
    ckpt_s1 = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)

    print("[*] Extracting Stage I atom embeddings + 41 CypGEM per-atom SMARTS masks...")
    atom_emb_all, atom_smarts_all, node_ptr_all, stalks_all = extract_stage1_atom_and_stalk_features(
        df_cyp, qm_data, conf_data, ckpt_s1, device
    )

    phys_cols = [
        "physchem_mr", "physchem_mw", "physchem_slogp", "physchem_arom_rings",
        "physchem_tpsa", "physchem_qed", "woo_benzodioxole", "woo_imidazole", "woo_piperidine",
    ]
    x_phys_raw = torch.tensor(df_cyp[phys_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

    vids_np = df_cyp["vertex_id"].to_numpy()
    umap_xy_cyp = cw_data["umap_coords_2d"][vids_np].numpy()
    clusters = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(umap_xy_cyp)
    target_n = 0.20 * len(df_cyp)
    best_cluster = min(range(5), key=lambda c: abs(np.sum(clusters == c) - target_n))
    test_idx = np.where(clusters == best_cluster)[0]
    train_pool = np.where(clusters != best_cluster)[0]

    rng = np.random.default_rng(42)
    perm_pool = rng.permutation(train_pool)
    n_val = max(1, int(0.10 * len(perm_pool)))
    val_idx = perm_pool[:n_val]
    train_idx = perm_pool[n_val:]
    print(
        f"[*] Balanced OOD Cluster Split: Train={len(train_idx):,} | Val={len(val_idx):,} "
        f"| OOD Test={len(test_idx):,} ({100.0*len(test_idx)/len(df_cyp):.1f}%)"
    )

    mu_p = x_phys_raw[train_idx].mean(dim=0, keepdim=True)
    sd_p = x_phys_raw[train_idx].std(dim=0, keepdim=True).clamp(min=1e-5)
    x_phys_norm = ((x_phys_raw - mu_p) / sd_p).clamp(-10.0, 10.0)

    mu_s = stalks_all[train_idx].mean(dim=0, keepdim=True)
    sd_s = stalks_all[train_idx].std(dim=0, keepdim=True).clamp(min=1e-5)
    stalks_norm = ((stalks_all - mu_s) / sd_s).clamp(-10.0, 10.0)

    pki_cols = [f"{iso}_pKi" for iso in ISOFORMS]
    y_np = df_cyp[pki_cols].to_numpy(dtype=np.float32)
    mask_np = (~np.isnan(y_np)).astype(np.float32)
    y_pki_all = torch.tensor(np.nan_to_num(y_np, nan=0.0), dtype=torch.float32)
    y_mask_all = torch.tensor(mask_np, dtype=torch.float32)

    torch.manual_seed(42)
    head = CYP450KineticsHead(
        atom_emb_dim=64, smarts_dim=41, stalk_dim=64, physchem_dim=len(phys_cols), som_dim=64, num_isoforms=5
    ).to(device)
    for m in head.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.25

    optimizer = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-3)
    max_epochs = 50
    patience = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    batch_size = 128

    print(f"[*] Training Stage II CYP450KineticsHead (max {max_epochs} epochs, patience={patience}, dropout=0.25)...")
    for ep in range(1, max_epochs + 1):
        head.train()
        perm = rng.permutation(train_idx)
        ep_loss, ep_sib, n_steps = 0.0, 0.0, 0

        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            if len(b_idx) < 4:
                continue
            b = slice_cached_batch(
                b_idx, atom_emb_all, atom_smarts_all, node_ptr_all,
                stalks_norm, x_phys_norm, y_pki_all, y_mask_all, device
            )
            optimizer.zero_grad()
            out = head(b["atom_emb"], b["atom_smarts"], b["node_ptr"], b["h_stalk"], b["x_physchem"])

            loss_pki = masked_huber_loss(out["pKi"], b["y_pki"], b["y_mask"])
            loss_mix = manifold_mixup_loss(head, out["z_inh"], b["y_pki"], b["y_mask"], rng)
            loss_sib = out["sib_entropy"]

            loss = loss_pki + 0.30 * loss_mix + 0.05 * loss_sib
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss_pki.item())
            ep_sib += float(loss_sib.item())
            n_steps += 1

        scheduler.step()
        val_loss, _ = evaluate_loss_and_preds(
            head, val_idx, atom_emb_all, atom_smarts_all, node_ptr_all,
            stalks_norm, x_phys_norm, y_pki_all, y_mask_all, device
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(head.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if ep in (1, 10, 20, 30, 40, 50) or no_improve == patience:
            print(
                f"    Epoch {ep:02d}/{max_epochs} | Train Huber={ep_loss/n_steps:.4f} | "
                f"Val Huber={val_loss:.4f} (best={best_val_loss:.4f} @ ep {best_epoch}) | SIB={ep_sib/n_steps:.4f}"
            )
        if no_improve >= patience:
            print(f"[*] Early stopping triggered at Epoch {ep}. Restoring best weights from Epoch {best_epoch}.")
            break

    head.load_state_dict(best_state)
    _, y_pred_test = evaluate_loss_and_preds(
        head, test_idx, atom_emb_all, atom_smarts_all, node_ptr_all,
        stalks_norm, x_phys_norm, y_pki_all, y_mask_all, device
    )
    y_true_test = y_pki_all[test_idx].numpy()
    m_test = y_mask_all[test_idx].numpy()

    rows = []
    for k, iso in enumerate(ISOFORMS):
        valid = m_test[:, k] > 0.5
        yt, yp = y_true_test[valid, k], y_pred_test[valid, k]
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        mae = float(np.mean(np.abs(yp - yt)))
        r_val = float(pearsonr(yt, yp)[0]) if len(yt) > 2 else 0.0
        gmfe, pct_2fold = compute_gmfe_and_2fold(yt, yp)
        rows.append({
            "Isoform": iso,
            "OOD_Test_N": int(valid.sum()),
            "pKi_RMSE": round(rmse, 4),
            "pKi_MAE": round(mae, 4),
            "Pearson_r": round(r_val, 4),
            "GMFE": round(gmfe, 3),
            "Within_2Fold_Pct": round(pct_2fold, 1),
        })

    df_res = pd.DataFrame(rows)
    BENCHMARK_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(BENCHMARK_CSV, index=False)

    STAGE2_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_huber": best_val_loss,
            "physchem_mean": mu_p,
            "physchem_std": sd_p,
            "stalk_mean": mu_s,
            "stalk_std": sd_s,
            "physchem_cols": phys_cols,
            "isoforms": ISOFORMS,
        },
        STAGE2_CKPT,
    )

    print(f"\nStage II OOD Benchmark (Balanced 80/20 OOD, Elapsed: {time.time()-t0:.1f}s)")
    print(df_res.to_string(index=False))
    print(f"\n[+] Saved Stage II benchmark -> {BENCHMARK_CSV.relative_to(PROJECT_ROOT)}")
    print(f"[+] Saved Stage II weights   -> {STAGE2_CKPT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()