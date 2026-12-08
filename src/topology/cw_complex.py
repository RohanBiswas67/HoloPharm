from pathlib import Path
from typing import Dict
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CW_PT = PROJECT_ROOT / "data" / "topology" / "cw_complex_data.pt"


class MolecularCWComplex:
    def __init__(self, pt_path: Path = DEFAULT_CW_PT, device: str = "cpu") -> None:
        self.data = torch.load(pt_path, map_location=device, weights_only=False)
        self.num_0cells: int = int(self.data["num_0cells"])
        self.num_1cells: int = int(self.data["num_1cells"])
        self.num_2cells: int = int(self.data["num_2cells"])

        self.B1_indices: torch.Tensor = self.data["B1_indices"]
        self.B1_values: torch.Tensor = self.data["B1_values"]
        self.B2_indices: torch.Tensor = self.data["B2_indices"]
        self.B2_values: torch.Tensor = self.data["B2_values"]

        self.edge_index: torch.Tensor = self.data["edge_index"]
        self.delta_y_edge: torch.Tensor = self.data["delta_y_edge"]
        self.edge_qm_shifts_10: torch.Tensor = self.data["edge_qm_shifts_10"]

        self.cycle_nodes_4: torch.Tensor = self.data["cycle_nodes_4"]
        self.cycle_edges_4: torch.Tensor = self.data["cycle_edges_4"]
        self.cycle_signs_4: torch.Tensor = self.data["cycle_signs_4"]
        self.dd_y_cycle: torch.Tensor = self.data["dd_y_cycle"]
        self.cycle_qm_curv_5: torch.Tensor = self.data["cycle_qm_curv_5"]

        self.umap_fold_id: torch.Tensor = self.data["umap_fold_id"]
        self.scaffold_fold_id: torch.Tensor = self.data["scaffold_fold_id"]

    def get_axv_split_masks(
        self, fold: int = 0, split_type: str = "umap"
    ) -> Dict[str, torch.Tensor]:
        fold_vec = self.umap_fold_id if split_type == "umap" else self.scaffold_fold_id
        test_mol = fold_vec == fold
        train_mol = ~test_mol

        u, v = self.edge_index[0], self.edge_index[1]
        u_test = test_mol[u]
        v_test = test_mol[v]

        train_edge = (~u_test) & (~v_test)
        compound_out_edge = u_test ^ v_test
        both_out_edge = u_test & v_test

        c_nodes = self.cycle_nodes_4
        c_in_test = test_mol[c_nodes].any(dim=1)

        return {
            "train_mol_mask": train_mol,
            "test_mol_mask": test_mol,
            "train_edge_mask": train_edge,
            "compound_out_edge_mask": compound_out_edge,
            "both_out_edge_mask": both_out_edge,
            "train_cycle_mask": ~c_in_test,
            "test_cycle_mask": c_in_test,
        }
