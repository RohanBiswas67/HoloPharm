from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CW_COMPLEX_PT = PROJECT_ROOT / "data" / "topology" / "cw_complex_data.pt"


class CayleyOrthogonalMap(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = d
        self.param_dim = d * (d - 1) // 2
        tril_idx = torch.tril_indices(row=d, col=d, offset=-1)
        self.register_buffer("tril_row", tril_idx[0])
        self.register_buffer("tril_col", tril_idx[1])
        self.register_buffer("eye_d", torch.eye(d))

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        e_count = params.size(0)
        a_mat = torch.zeros((e_count, self.d, self.d), device=params.device, dtype=params.dtype)
        a_mat[:, self.tril_row, self.tril_col] = params
        a_skew = a_mat - a_mat.transpose(-2, -1)
        eye = self.eye_d.to(dtype=params.dtype).unsqueeze(0)
        q_mat = torch.linalg.solve(eye - 0.5 * a_skew, eye + 0.5 * a_skew)
        return q_mat


class OrthogonalSheafLearner(nn.Module):
    def __init__(self, stalk_dim: int, channels: int, edge_qm_dim: int = 10) -> None:
        super().__init__()
        self.d = stalk_dim
        self.channels = channels
        self.flat_dim = stalk_dim * channels
        self.cayley = CayleyOrthogonalMap(stalk_dim)

        in_dim = 2 * self.flat_dim + edge_qm_dim
        self.map_mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.Tanh(),
            nn.Linear(64, self.cayley.param_dim),
            nn.Tanh(),
        )
        self.weight_mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        h_flat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_qm_shifts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, v = edge_index[0], edge_index[1]
        h_u = h_flat[u]
        h_v = h_flat[v]

        cat_uv = torch.cat([h_u, h_v, edge_qm_shifts], dim=-1)
        cat_vu = torch.cat([h_v, h_u, -edge_qm_shifts], dim=-1)

        F_u = self.cayley(self.map_mlp(cat_uv))
        F_v = self.cayley(self.map_mlp(cat_vu))

        w_e = torch.sigmoid(self.weight_mlp(cat_uv) + self.weight_mlp(cat_vu)).squeeze(-1)
        return F_u, F_v, w_e


class BundleSheafDiffusionLayer(nn.Module):
    def __init__(self, stalk_dim: int, channels: int, edge_qm_dim: int = 10, dropout: float = 0.1) -> None:
        super().__init__()
        self.d = stalk_dim
        self.channels = channels
        self.dropout = dropout

        self.sheaf_learner = OrthogonalSheafLearner(stalk_dim, channels, edge_qm_dim)
        self.lin_left = nn.Linear(stalk_dim, stalk_dim, bias=False)
        self.lin_right = nn.Linear(channels, channels, bias=False)
        nn.init.eye_(self.lin_left.weight)
        nn.init.orthogonal_(self.lin_right.weight)

        self.epsilon = nn.Parameter(torch.zeros(1, stalk_dim, 1))

    def apply_norm_sheaf_laplacian(
        self,
        H: torch.Tensor,
        edge_index: torch.Tensor,
        F_u: torch.Tensor,
        F_v: torch.Tensor,
        w_e: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = H.size(0)
        u, v = edge_index[0], edge_index[1]
        w2 = w_e * w_e  

        deg = torch.ones(n_nodes, device=H.device, dtype=H.dtype)
        deg.index_add_(0, u, w2)
        deg.index_add_(0, v, w2)
        d_inv_sqrt = deg.pow(-0.5)  

        H_norm = H * d_inv_sqrt.view(-1, 1, 1)

        Fu_Hu = torch.bmm(F_u, H_norm[u])  
        Fv_Hv = torch.bmm(F_v, H_norm[v])  
        diff_e = Fv_Hv - Fu_Hu

        w2_view = w2.view(-1, 1, 1)
        msg_u = -w2_view * torch.bmm(F_u.transpose(-2, -1), diff_e)
        msg_v = +w2_view * torch.bmm(F_v.transpose(-2, -1), diff_e)

        out = torch.zeros_like(H)
        out.index_add_(0, u, msg_u)
        out.index_add_(0, v, msg_v)

        return out * d_inv_sqrt.view(-1, 1, 1)

    def forward(
        self,
        H: torch.Tensor,
        edge_index: torch.Tensor,
        edge_qm_shifts: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        h_flat = H.reshape(H.size(0), -1)
        F_u, F_v, w_e = self.sheaf_learner(h_flat, edge_index, edge_qm_shifts)

        H_drop = F.dropout(H, p=self.dropout, training=self.training)
        H_trans = self.lin_left(H_drop.transpose(1, 2)).transpose(1, 2)
        H_trans = self.lin_right(H_trans)

        lap_H = self.apply_norm_sheaf_laplacian(H_trans, edge_index, F_u, F_v, w_e)
        lap_H = F.elu(lap_H)

        coeff = 1.0 + torch.tanh(self.epsilon)
        H_next = coeff * H - lap_H
        return H_next, (F_u, F_v, w_e)


class SheafEdgeFlowAndPlaquetteCurvature(nn.Module):
    def __init__(self, stalk_dim: int, channels: int, edge_qm_dim: int = 10) -> None:
        super().__init__()
        self.d = stalk_dim
        self.channels = channels
        self.flat_dim = stalk_dim * channels

        self.w_odd_diff = nn.Linear(self.flat_dim, self.flat_dim, bias=False)
        self.w_odd_qm = nn.Linear(edge_qm_dim, self.flat_dim, bias=False)
        self.w_even_gate = nn.Linear(self.flat_dim, self.flat_dim, bias=True)

        self.edge_readout = nn.Linear(self.flat_dim, 1, bias=False)
        self.cycle_readout = nn.Linear(self.flat_dim, 1, bias=False)

    def compute_edge_flow(
        self,
        H: torch.Tensor,
        edge_index: torch.Tensor,
        F_u: torch.Tensor,
        F_v: torch.Tensor,
        edge_qm_shifts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u, v = edge_index[0], edge_index[1]
        Fu_Hu = torch.bmm(F_u, H[u])  
        Fv_Hv = torch.bmm(F_v, H[v])  
        diff_cobound = Fv_Hv - Fu_Hu  
        sum_sym = Fu_Hu + Fv_Hv       

        diff_flat = diff_cobound.reshape(-1, self.flat_dim)
        sum_flat = sum_sym.reshape(-1, self.flat_dim)

        odd_term = torch.tanh(self.w_odd_diff(diff_flat) + self.w_odd_qm(edge_qm_shifts))
        even_gate = torch.sigmoid(self.w_even_gate(sum_flat))
        psi_edge = (odd_term * even_gate).view(-1, self.d, self.channels)

        omega = diff_cobound + psi_edge  
        delta_y_hat = self.edge_readout(omega.reshape(-1, self.flat_dim)).squeeze(-1)
        return omega, delta_y_hat

    def compute_plaquette_curvature(
        self,
        omega: torch.Tensor,
        F_u: torch.Tensor,
        F_v: torch.Tensor,
        edge_index: torch.Tensor,
        cycle_nodes_4: torch.Tensor,
        cycle_edges_4: torch.Tensor,
        cycle_signs_4: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1, e2, e3, e4 = cycle_edges_4[:, 0], cycle_edges_4[:, 1], cycle_edges_4[:, 2], cycle_edges_4[:, 3]
        s1, s2, s3, s4 = cycle_signs_4[:, 0], cycle_signs_4[:, 1], cycle_signs_4[:, 2], cycle_signs_4[:, 3]

        def align_edge(eid: torch.Tensor, is_fwd: torch.Tensor):
            mask_mat = is_fwd.view(-1, 1, 1)
            f_tail = torch.where(mask_mat, F_u[eid], F_v[eid])
            f_head = torch.where(mask_mat, F_v[eid], F_u[eid])
            sign_fwd = torch.where(is_fwd, 1.0, -1.0).view(-1, 1, 1)
            om_fwd = sign_fwd * omega[eid]
            return f_tail, f_head, om_fwd

        F_00_e1, F_10_e1, om_e1 = align_edge(e1, s1 > 0)
        F_10_e2, F_11_e2, om_e2 = align_edge(e2, s2 > 0)
        F_00_e3, F_01_e3, om_e3 = align_edge(e3, s3 < 0)
        F_01_e4, F_11_e4, om_e4 = align_edge(e4, s4 < 0)

        
        P_00_10 = torch.bmm(F_10_e1.transpose(-2, -1), F_00_e1)
        P_10_11 = torch.bmm(F_11_e2.transpose(-2, -1), F_10_e2)
        P_00_01 = torch.bmm(F_01_e3.transpose(-2, -1), F_00_e3)
        P_01_11 = torch.bmm(F_11_e4.transpose(-2, -1), F_01_e4)

        F_e1_c = torch.bmm(P_10_11, F_10_e1.transpose(-2, -1))
        F_e2_c = F_11_e2.transpose(-2, -1)
        F_e3_c = torch.bmm(P_01_11, F_01_e3.transpose(-2, -1))
        F_e4_c = F_11_e4.transpose(-2, -1)

        Omega_c = (
            torch.bmm(F_e1_c, om_e1)
            + torch.bmm(F_e2_c, om_e2)
            - torch.bmm(F_e3_c, om_e3)
            - torch.bmm(F_e4_c, om_e4)
        )

        P_path1 = torch.bmm(P_10_11, P_00_10)
        P_path2 = torch.bmm(P_01_11, P_00_01)
        holonomy_defect = torch.norm(P_path2 - P_path1, p="fro", dim=(-2, -1))

        dd_y_hat = self.cycle_readout(Omega_c.reshape(-1, self.flat_dim)).squeeze(-1)
        return Omega_c, dd_y_hat, holonomy_defect


def run_verification_suite() -> None:
    print("Cellular Sheaf O(d) Operators & Plaquette Holonomy")
    cw_data = torch.load(CW_COMPLEX_PT, map_location="cpu", weights_only=False)

    torch.manual_seed(42)
    n0 = int(cw_data["num_0cells"])
    d, f = 4, 16
    edge_index = cw_data["edge_index"]
    edge_qm = cw_data["edge_qm_shifts_10"]
    
    edge_qm = torch.nan_to_num(edge_qm, nan=0.0).clamp(-50.0, 50.0) / 10.0

    H0 = torch.randn(n0, d, f)

    sheaf_layer = BundleSheafDiffusionLayer(stalk_dim=d, channels=f, edge_qm_dim=10, dropout=0.0)
    flow_head = SheafEdgeFlowAndPlaquetteCurvature(stalk_dim=d, channels=f, edge_qm_dim=10)
    sheaf_layer.eval()
    flow_head.eval()

    with torch.no_grad():
        H1, (F_u, F_v, w_e) = sheaf_layer(H0, edge_index, edge_qm)

        eye_d = torch.eye(d).unsqueeze(0)
        orth_err_u = float((torch.bmm(F_u.transpose(-2, -1), F_u) - eye_d).abs().max().item())
        orth_err_v = float((torch.bmm(F_v.transpose(-2, -1), F_v) - eye_d).abs().max().item())
        print(f"[+] Test 1 (O(d) Orthogonality across 101,675 edges): max ||F^T F - I|| = {max(orth_err_u, orth_err_v):.2e}")
        assert max(orth_err_u, orth_err_v) < 1e-5

        sub_e = edge_index[:, :256]
        sub_qm = edge_qm[:256]
        sub_F_u, sub_F_v, _ = sheaf_layer.sheaf_learner(H1.reshape(n0, -1), sub_e, sub_qm)
        _, dy_uv = flow_head.compute_edge_flow(H1, sub_e, sub_F_u, sub_F_v, sub_qm)

        
        sub_e_rev = torch.stack([sub_e[1], sub_e[0]], dim=0)
        sub_F_v_rev, sub_F_u_rev, _ = sheaf_layer.sheaf_learner(H1.reshape(n0, -1), sub_e_rev, -sub_qm)
        _, dy_vu = flow_head.compute_edge_flow(H1, sub_e_rev, sub_F_v_rev, sub_F_u_rev, -sub_qm)

        sub_e_self = torch.stack([sub_e[0], sub_e[0]], dim=0)
        zero_qm = torch.zeros_like(sub_qm)
        sub_F_self1, sub_F_self2, _ = sheaf_layer.sheaf_learner(H1.reshape(n0, -1), sub_e_self, zero_qm)
        _, dy_uu = flow_head.compute_edge_flow(H1, sub_e_self, sub_F_self1, sub_F_self2, zero_qm)

        inv1_err = float(dy_uu.abs().max().item())
        inv2_err = float((dy_uv + dy_vu).abs().max().item())
        print(f"[+] Test 2 (DeepDelta Invariants): Self-Zero max |f(u,u)| = {inv1_err:.2e}, Antisym max |f(u,v)+f(v,u)| = {inv2_err:.2e}")
        assert inv1_err < 1e-6 and inv2_err < 1e-5

        u_all, v_all = edge_index[0], edge_index[1]
        omega_exact = torch.bmm(F_v, H1[v_all]) - torch.bmm(F_u, H1[u_all])
        Omega_c, dd_y_hat, hol_defect = flow_head.compute_plaquette_curvature(
            omega_exact,
            F_u,
            F_v,
            edge_index,
            cw_data["cycle_nodes_4"],
            cw_data["cycle_edges_4"],
            cw_data["cycle_signs_4"],
        )

        I_edges = torch.eye(d).unsqueeze(0).expand(edge_index.size(1), -1, -1)
        omega_flat = H1[v_all] - H1[u_all]
        Omega_flat, _, hol_flat = flow_head.compute_plaquette_curvature(
            omega_flat,
            I_edges,
            I_edges,
            edge_index,
            cw_data["cycle_nodes_4"],
            cw_data["cycle_edges_4"],
            cw_data["cycle_signs_4"],
        )
        flat_err = float(Omega_flat.abs().max().item())
        print(
            f"[+] Test 3 (Theorem 2 Plaquette Curvature on 3,860 2-cells): "
            f"Flat-Sheaf max |Omega_c| = {flat_err:.2e}, "
            f"Curved O(d)-Bundle mean ||Omega_c|| = {Omega_c.norm(dim=(-2,-1)).mean().item():.4f}, "
            f"mean Holonomy Defect = {hol_defect.mean().item():.4f}"
        )
        assert flat_err < 1e-5
    print("[+] Cellular Sheaf Operators & Plaquette Holonomy PASSED all verification tests.")


if __name__ == "__main__":
    run_verification_suite()