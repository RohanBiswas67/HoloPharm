from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ISOFORMS = ["CYP3A4", "CYP2D6", "CYP2C9", "CYP2C19", "CYP1A2"]


class CYP450KineticsHead(nn.Module):
    def __init__(
        self,
        atom_emb_dim: int = 64,
        smarts_dim: int = 41,
        stalk_dim: int = 64,
        physchem_dim: int = 9,
        som_dim: int = 64,
        num_isoforms: int = 5,
    ) -> None:
        super().__init__()
        self.num_isoforms = num_isoforms
        self.som_dim = som_dim

        self.atom_som_mlp = nn.Sequential(
            nn.Linear(atom_emb_dim + smarts_dim + stalk_dim, som_dim),
            nn.LayerNorm(som_dim),
            nn.SiLU(),
            nn.Linear(som_dim, som_dim),
            nn.SiLU(),
        )
        self.isoform_queries = nn.Parameter(torch.randn(num_isoforms, som_dim) * 0.1)
        self.smarts_prior = nn.Linear(smarts_dim, num_isoforms, bias=False)

        sub_in_dim = som_dim + stalk_dim + physchem_dim
        self.substrate_trunk = nn.Sequential(
            nn.Linear(sub_in_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head_km = nn.Linear(96, 1)
        self.head_vmax = nn.Linear(96, 1)

        inh_in_dim = 2 * som_dim + stalk_dim + physchem_dim
        self.inhibitor_trunk = nn.Sequential(
            nn.Linear(inh_in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.head_pki = nn.Linear(96, num_isoforms)
        self.head_ki_half = nn.Linear(96, num_isoforms)
        self.head_mbi_gate = nn.Linear(96, num_isoforms)
        self.head_kinact = nn.Linear(96, num_isoforms)

        self.transporter_head = nn.Sequential(
            nn.Linear(stalk_dim + physchem_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def _compute_som_attention(
        self,
        atom_emb: torch.Tensor,
        atom_smarts: torch.Tensor,
        h_stalk: torch.Tensor,
        node_ptr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        
        batch_size = node_ptr.numel() - 1
        device = atom_emb.device
        dtype = atom_emb.dtype

        counts = node_ptr[1:] - node_ptr[:-1]
        stalk_per_atom = torch.repeat_interleave(h_stalk, counts, dim=0)

        u_atom = self.atom_som_mlp(torch.cat([atom_emb, atom_smarts, stalk_per_atom], dim=-1))
        scores = (u_atom @ self.isoform_queries.T) / (self.som_dim ** 0.5) + self.smarts_prior(atom_smarts)
        som_probs = torch.sigmoid(scores)

        som_attn = torch.zeros_like(scores)
        c_sub_list = []
        c_max_list = []
        c_mean_list = []
        entropies = []

        for b in range(batch_size):
            s, e = int(node_ptr[b].item()), int(node_ptr[b + 1].item())
            if e <= s:
                c_sub_list.append(torch.zeros((self.num_isoforms, self.som_dim), device=device, dtype=dtype))
                c_max_list.append(torch.zeros(self.som_dim, device=device, dtype=dtype))
                c_mean_list.append(torch.zeros(self.som_dim, device=device, dtype=dtype))
                continue

            sc_b = scores[s:e]  
            u_b = u_atom[s:e]   
            alpha_b = F.softmax(sc_b, dim=0)  
            som_attn[s:e] = alpha_b

            ent_b = -(alpha_b * torch.log(alpha_b.clamp(min=1e-8))).sum(dim=0).mean()
            entropies.append(ent_b / (torch.log(torch.tensor(float(e - s) + 1.0, device=device))))

            c_sub_list.append(alpha_b.T @ u_b)
            c_max_list.append(u_b.max(dim=0).values)
            c_mean_list.append(u_b.mean(dim=0))

        c_sub = torch.stack(c_sub_list, dim=0)    
        c_max = torch.stack(c_max_list, dim=0)    
        c_mean = torch.stack(c_mean_list, dim=0)  
        sib_entropy = torch.stack(entropies).mean() if entropies else torch.tensor(0.0, device=device)
        return som_probs, som_attn, sib_entropy, c_sub, c_max, c_mean

    def decode_from_inh_latent(self, z_inh: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        pki = 7.0 + 4.0 * torch.tanh(self.head_pki(z_inh) / 2.0)
        ki_uM = torch.pow(10.0, 6.0 - pki)

        log10_ki_half = 3.0 * torch.tanh(self.head_ki_half(z_inh))
        ki_half_uM = torch.pow(10.0, log10_ki_half)
        mbi_prob = torch.sigmoid(self.head_mbi_gate(z_inh))
        k_inact_min = mbi_prob * F.softplus(self.head_kinact(z_inh)).clamp(max=1.0)

        return {
            "pKi": pki,
            "Ki_uM": ki_uM,
            "KI_half_uM": ki_half_uM,
            "mbi_prob": mbi_prob,
            "k_inact_min": k_inact_min,
        }

    def forward(
        self,
        atom_emb: torch.Tensor,
        atom_smarts: torch.Tensor,
        node_ptr: torch.Tensor,
        h_stalk: torch.Tensor,
        x_physchem: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        som_probs, som_attn, sib_entropy, c_sub, c_max, c_mean = self._compute_som_attention(
            atom_emb, atom_smarts, h_stalk, node_ptr
        )

        B = h_stalk.size(0)
        stalk_exp = h_stalk.unsqueeze(1).expand(B, self.num_isoforms, -1)
        phys_exp = x_physchem.unsqueeze(1).expand(B, self.num_isoforms, -1)
        z_sub = self.substrate_trunk(torch.cat([c_sub, stalk_exp, phys_exp], dim=-1))
        km_uM = torch.exp(self.head_km(z_sub).squeeze(-1).clamp(-4.6, 6.9))
        vmax = F.softplus(self.head_vmax(z_sub).squeeze(-1)) + 1e-4

        z_inh = self.inhibitor_trunk(torch.cat([c_max, c_mean, h_stalk, x_physchem], dim=-1)) 
        inh_out = self.decode_from_inh_latent(z_inh)

        tp_raw = self.transporter_head(torch.cat([h_stalk, x_physchem], dim=-1))
        pgp_ki_uM = torch.pow(10.0, 3.0 * torch.tanh(tp_raw[:, 0]))
        fu_plasma = torch.sigmoid(tp_raw[:, 1]).clamp(min=0.001, max=0.999)

        return {
            **inh_out,
            "z_inh": z_inh,
            "Km_uM": km_uM,
            "Vmax": vmax,
            "Pgp_Ki_uM": pgp_ki_uM,
            "fu_plasma": fu_plasma,
            "som_probs": som_probs,
            "som_attn": som_attn,
            "sib_entropy": sib_entropy,
        }