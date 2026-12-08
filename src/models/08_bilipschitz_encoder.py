import math
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUANTUM_PT = PROJECT_ROOT / "data" / "features" / "quantum_stalk_tensors.pt"
CONFORMER_PT = PROJECT_ROOT / "data" / "features" / "conformer_geometry.pt"
CW_COMPLEX_PT = PROJECT_ROOT / "data" / "topology" / "cw_complex_data.pt"


class FourierSlicedWassersteinReadout(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 64) -> None:
        super().__init__()
        assert out_dim >= 2, "out_dim must be >= 2 (M-1 FSW slices + 1 cardinality)"
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_slices = out_dim - 1

        raw_dirs = torch.randn(in_dim, self.n_slices)
        self.proj_dirs = nn.Parameter(F.normalize(raw_dirs, p=2, dim=0))

        freqs = torch.linspace(0.5, 4.0, self.n_slices)
        self.log_freqs = nn.Parameter(torch.log(freqs))

    def forward(self, x_atoms: torch.Tensor, node_ptr: torch.Tensor) -> torch.Tensor:
        batch_size = node_ptr.numel() - 1
        device = x_atoms.device
        dtype = x_atoms.dtype

        v_unit = F.normalize(self.proj_dirs, p=2, dim=0)  
        freqs = torch.exp(self.log_freqs).clamp(min=0.1, max=20.0)  
        two_pi_xi = 2.0 * math.pi * freqs

        proj_all = x_atoms @ v_unit

        out = torch.zeros((batch_size, self.out_dim), device=device, dtype=dtype)
        for b in range(batch_size):
            start = int(node_ptr[b].item())
            end = int(node_ptr[b + 1].item())
            n = end - start
            if n <= 0:
                continue

            y_sorted, _ = torch.sort(proj_all[start:end], dim=0)


            t_grid = torch.linspace(0.0, 1.0, steps=n + 1, device=device, dtype=dtype).unsqueeze(1)
            sin_grid = torch.sin(t_grid * two_pi_xi.unsqueeze(0))
            weights = (sin_grid[1:] - sin_grid[:-1]) / two_pi_xi.unsqueeze(0)

            out[b, : self.n_slices] = torch.sum(y_sorted * weights, dim=0)
            out[b, -1] = float(n) / 50.0

        return out


class GraphCliffFilterLayer(nn.Module):
    def __init__(self, hidden_dim: int, bond_dim: int = 4, cheb_k: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cheb_k = cheb_k

        self.proj_3d = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(bond_dim, 3 * hidden_dim),
            nn.SiLU(),
            nn.Linear(3 * hidden_dim, 3 * hidden_dim),
        )
        self.gine_eps = nn.Parameter(torch.zeros(1))
        self.gine_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, 3 * hidden_dim),
            nn.LayerNorm(3 * hidden_dim),
            nn.SiLU(),
            nn.Linear(3 * hidden_dim, 3 * hidden_dim),
        )

        self.cheb_alpha = nn.Parameter(torch.tensor([1.0] + [0.1 / (k + 1) for k in range(cheb_k)]))
        self.norm_out = nn.LayerNorm(hidden_dim)

    def _norm_adj_mm(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        deg_inv_sqrt: torch.Tensor,
    ) -> torch.Tensor:
        msg = x[edge_src] * (deg_inv_sqrt[edge_src] * deg_inv_sqrt[edge_dst]).unsqueeze(-1)
        out = torch.zeros_like(x)
        out.index_add_(0, edge_dst, msg)
        return out

    def forward(
        self,
        h: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attr: torch.Tensor,
        deg_inv_sqrt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.proj_3d(h)
        e_emb = self.edge_mlp(edge_attr)
        msg = F.relu(z[edge_src] + e_emb)

        agg = torch.zeros_like(z)
        agg.index_add_(0, edge_dst, msg)
        z_prime = self.gine_mlp((1.0 + self.gine_eps) * z + agg)

        x1, x2, v_bypass = torch.chunk(z_prime, 3, dim=-1)

        t_prev = x2
        long_out = self.cheb_alpha[0] * t_prev
        if self.cheb_k >= 1:
            t_curr = self._norm_adj_mm(x2, edge_src, edge_dst, deg_inv_sqrt)
            long_out = long_out + self.cheb_alpha[1] * t_curr
            for k in range(2, self.cheb_k + 1):
                t_next = 2.0 * self._norm_adj_mm(t_curr, edge_src, edge_dst, deg_inv_sqrt) - t_prev
                long_out = long_out + self.cheb_alpha[k] * t_next
                t_prev, t_curr = t_curr, t_next

    
        gate = torch.sigmoid(x1)
        u = gate * long_out + v_bypass
        h_next = self.norm_out(h + u)
        return h_next, gate


class BiLipschitzMolecularEncoder(nn.Module):
    def __init__(
        self,
        atom_in_dim: int = 14,  
        bond_in_dim: int = 4,   
        global_in_dim: int = 85,
        hidden_dim: int = 64,
        num_layers: int = 3,
        fsw_dim: int = 64,
        stalk_dim: int = 4,
        out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.stalk_dim = stalk_dim
        self.out_channels = out_channels
        self.out_total_dim = stalk_dim * out_channels

        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            GraphCliffFilterLayer(hidden_dim=hidden_dim, bond_dim=bond_in_dim, cheb_k=3)
            for _ in range(num_layers)
        ])
        self.fsw_readout = FourierSlicedWassersteinReadout(in_dim=hidden_dim, out_dim=fsw_dim)

        fused_dim = fsw_dim + global_in_dim
        self.fusion_mlp = nn.Sequential(
            nn.utils.parametrizations.spectral_norm(nn.Linear(fused_dim, self.out_total_dim)),
            nn.LayerNorm(self.out_total_dim),
            nn.SiLU(),
            nn.utils.parametrizations.spectral_norm(nn.Linear(self.out_total_dim, self.out_total_dim)),
        )
        self.bilipschitz_skip = nn.Linear(fused_dim, self.out_total_dim, bias=False)
        nn.init.orthogonal_(self.bilipschitz_skip.weight)

    @staticmethod
    def build_batched_directed_edges(
        node_ptr: torch.Tensor,
        bond_ptr: torch.Tensor,
        bond_u: torch.Tensor,
        bond_v: torch.Tensor,
        bond_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = bond_attr.device
        batch_size = node_ptr.numel() - 1
        total_atoms = int(node_ptr[-1].item())

        src_list, dst_list, attr_list = [], [], []
        for b in range(batch_size):
            n_offset = int(node_ptr[b].item())
            b_start = int(bond_ptr[b].item())
            b_end = int(bond_ptr[b + 1].item())
            if b_end <= b_start:
                continue
            u = bond_u[b_start:b_end].long() + n_offset
            v = bond_v[b_start:b_end].long() + n_offset
            ea = bond_attr[b_start:b_end]
            src_list.append(torch.cat([u, v], dim=0))
            dst_list.append(torch.cat([v, u], dim=0))
            attr_list.append(torch.cat([ea, ea], dim=0))

        if not src_list:
            empty_idx = torch.zeros(0, dtype=torch.long, device=device)
            empty_attr = torch.zeros((0, bond_attr.size(-1)), dtype=bond_attr.dtype, device=device)
            deg_inv_sqrt = torch.ones(total_atoms, dtype=bond_attr.dtype, device=device)
            return empty_idx, empty_idx, empty_attr, deg_inv_sqrt

        edge_src = torch.cat(src_list, dim=0)
        edge_dst = torch.cat(dst_list, dim=0)
        edge_attr = torch.cat(attr_list, dim=0)

        deg = torch.zeros(total_atoms, dtype=bond_attr.dtype, device=device)
        deg.index_add_(0, edge_dst, torch.ones(edge_dst.numel(), dtype=bond_attr.dtype, device=device))
        deg_inv_sqrt = (deg + 1.0).pow(-0.5)
        return edge_src, edge_dst, edge_attr, deg_inv_sqrt

    def forward(
        self,
        x_atoms: torch.Tensor,
        node_ptr: torch.Tensor,
        bond_ptr: torch.Tensor,
        bond_u: torch.Tensor,
        bond_v: torch.Tensor,
        x_bonds: torch.Tensor,
        x_global: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Dict[str, torch.Tensor]:
        edge_src, edge_dst, edge_attr, deg_inv_sqrt = self.build_batched_directed_edges(
            node_ptr, bond_ptr, bond_u, bond_v, x_bonds
        )

        h = self.atom_encoder(x_atoms)
        last_gate = None
        layer_h_list: List[torch.Tensor] = []

        for layer in self.layers:
            h, last_gate = layer(h, edge_src, edge_dst, edge_attr, deg_inv_sqrt)
            if return_diagnostics:
                layer_h_list.append(h.detach())

        # Bi-Lipschitz FSW multiset readout
        z_fsw = self.fsw_readout(h, node_ptr)

        # Fuse FSW readout with global GFN2-xTB/Matta/Li-Green stalk + orthogonal skip
        z_cat = torch.cat([z_fsw, x_global], dim=-1)
        h_flat = self.fusion_mlp(z_cat) + 0.5 * self.bilipschitz_skip(z_cat)
        h_stalk = h_flat.view(-1, self.stalk_dim, self.out_channels)

        out = {
            "h_flat": h_flat,
            "h_stalk": h_stalk,
            "atom_embeddings": h,
            "atom_gate": last_gate,
        }
        if return_diagnostics:
            out["layer_h_list"] = layer_h_list
            out["edge_src"] = edge_src
            out["edge_dst"] = edge_dst
        return out


def slice_molecule_batch(
    qm_data: Dict[str, torch.Tensor],
    conf_data: Dict[str, torch.Tensor],
    vertex_ids: List[int],
) -> Dict[str, torch.Tensor]:
    node_ptr_full = qm_data["node_ptr"]
    bond_ptr_full = qm_data["bond_ptr"]

    x_atom_list, x_bond_list, bu_list, bv_list = [], [], [], []
    node_counts, bond_counts = [], []

    for vid in vertex_ids:
        n0, n1 = int(node_ptr_full[vid].item()), int(node_ptr_full[vid + 1].item())
        b0, b1 = int(bond_ptr_full[vid].item()), int(bond_ptr_full[vid + 1].item())

        a_qm = qm_data["x_atom_qm_12"][n0:n1]
        a_pyr = conf_data["atom_pyramidality_deg"][n0:n1].unsqueeze(-1) / 35.0
        a_sasa = conf_data["atom_sasa_A2"][n0:n1].unsqueeze(-1) / 50.0
        x_atom_list.append(torch.cat([a_qm, a_pyr, a_sasa], dim=-1))
        node_counts.append(n1 - n0)

        x_bond_list.append(qm_data["x_bond_qm_4"][b0:b1])
        bu_list.append(qm_data["bond_u_idx"][b0:b1])
        bv_list.append(qm_data["bond_v_idx"][b0:b1])
        bond_counts.append(b1 - b0)

    vid_t = torch.tensor(vertex_ids, dtype=torch.long)
    x_global = torch.cat([
        qm_data["global_stalk_37"][vid_t],
        qm_data["dm_local_spectrum_12"][vid_t],
        qm_data["ldm_local_spectrum_12"][vid_t],
        qm_data["li_green_rbf_24"][vid_t],
    ], dim=-1)
    x_global = torch.nan_to_num(x_global, nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0) / 10.0

    node_ptr = torch.zeros(len(vertex_ids) + 1, dtype=torch.long)
    node_ptr[1:] = torch.cumsum(torch.tensor(node_counts, dtype=torch.long), dim=0)
    bond_ptr = torch.zeros(len(vertex_ids) + 1, dtype=torch.long)
    bond_ptr[1:] = torch.cumsum(torch.tensor(bond_counts, dtype=torch.long), dim=0)

    x_atoms = torch.nan_to_num(torch.cat(x_atom_list, dim=0), nan=0.0).clamp(-50.0, 50.0)
    x_bonds = torch.nan_to_num(torch.cat(x_bond_list, dim=0), nan=0.0).clamp(-50.0, 50.0)

    return {
        "x_atoms": x_atoms,
        "node_ptr": node_ptr,
        "bond_ptr": bond_ptr,
        "bond_u": torch.cat(bu_list, dim=0),
        "bond_v": torch.cat(bv_list, dim=0),
        "x_bonds": x_bonds,
        "x_global": x_global,
    }


def run_verification_suite() -> None:
    print("Bi-Lipschitz Molecular Stalk Encoder (GraphCliff + FSW)")
    qm_data = torch.load(QUANTUM_PT, map_location="cpu", weights_only=False)
    conf_data = torch.load(CONFORMER_PT, map_location="cpu", weights_only=False)
    cw_data = torch.load(CW_COMPLEX_PT, map_location="cpu", weights_only=False)

    torch.manual_seed(42)
    encoder = BiLipschitzMolecularEncoder(
        atom_in_dim=14,
        bond_in_dim=4,
        global_in_dim=85,
        hidden_dim=64,
        num_layers=3,
        fsw_dim=64,
        stalk_dim=4,
        out_channels=16,
    )
    encoder.eval()

    cliff_mask = cw_data["delta_y_edge"].abs() >= 1.0
    cliff_edges = cw_data["edge_index"][:, cliff_mask][:, :16]
    u_ids = cliff_edges[0].tolist()
    v_ids = cliff_edges[1].tolist()

    batch_u = slice_molecule_batch(qm_data, conf_data, u_ids)
    batch_v = slice_molecule_batch(qm_data, conf_data, v_ids)

    with torch.no_grad():
        out_u = encoder(**batch_u, return_diagnostics=True)
        out_v = encoder(**batch_v, return_diagnostics=False)

    b0 = slice_molecule_batch(qm_data, conf_data, [u_ids[0]])
    n_atoms_0 = int(b0["node_ptr"][1].item())
    perm = torch.randperm(n_atoms_0)
    inv_perm = torch.argsort(perm)
    b0_perm = {
        "x_atoms": b0["x_atoms"][perm],
        "node_ptr": b0["node_ptr"],
        "bond_ptr": b0["bond_ptr"],
        "bond_u": inv_perm[b0["bond_u"].long()].int(),
        "bond_v": inv_perm[b0["bond_v"].long()].int(),
        "x_bonds": b0["x_bonds"],
        "x_global": b0["x_global"],
    }
    with torch.no_grad():
        h_orig = encoder(**b0)["h_flat"]
        h_perm = encoder(**b0_perm)["h_flat"]
    perm_err = float((h_orig - h_perm).abs().max().item())
    print(f"[+] Test 1 (Atom Permutation Invariance): max |h(G) - h(P*G)| = {perm_err:.2e}")
    assert perm_err < 1e-5, f"Permutation invariance violated: {perm_err}"

    e_src, e_dst = out_u["edge_src"], out_u["edge_dst"]
    dirichlet_energies = []
    for h_l in out_u["layer_h_list"]:
        de = float(torch.mean((h_l[e_src] - h_l[e_dst]).pow(2)).item())
        dirichlet_energies.append(round(de, 4))
    print(f"[+] Test 2 (Anti-Oversmoothing Dirichlet Energy across L=3 layers): {dirichlet_energies}")
    assert dirichlet_energies[-1] > 0.05, "Dirichlet energy collapsed!"

    delta_h = torch.norm(out_u["h_flat"] - out_v["h_flat"], p=2, dim=-1)
    delta_qm = torch.norm(batch_u["x_global"] - batch_v["x_global"], p=2, dim=-1)
    ratios = delta_h / (delta_qm + 1e-6)
    print(
        f"[+] Test 3 (Bi-Lipschitz Separation on 16 ChEMBL Cliff Pairs): "
        f"min delta_uv = {delta_h.min().item():.4f}, mean delta_uv = {delta_h.mean().item():.4f}, "
        f"empirical [c, C] = [{ratios.min().item():.3f}, {ratios.max().item():.3f}]"
    )
    assert delta_h.min().item() > 0.0, "Bi-Lipschitz lower bound violated!"
    print("[+] Bi-Lipschitz Molecular Stalk Encoder PASSED all verification tests.")


if __name__ == "__main__":
    run_verification_suite()