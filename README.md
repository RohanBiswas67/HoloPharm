# HoloPharm (CliffODE)

**A Sheaf-Theoretic and Differentiable Neural-Dynamical Framework for Thermodynamic Non-Additivity and Regimen-Level Toxicity Cliffs**

HoloPharm bridges three disconnected domains (quantum cheminformatics, cellular sheaf
cohomology, and mechanistic systems pharmacology) into a single end-to-end differentiable
pipeline executable on consumer hardware (4 GB RAM CPU + optional GPU).

---

## Core Architecture (Stages I–III)

1. **Zero-Noise Intra-Assay Curation & Native Quantum Stalks:**
   - Filters 39,030 ChEMBL `confidence_score == 9` records across 19 pathogen, CYP450,
     UGT1A1, PXR, and transporter targets down to **37,365** curated `(assay, compound)`
     pairs (`23,144` unique InChIKeys).
   - Extracts **17,040** active 0-cell molecules ($\mathcal{M}_0$), **101,675** strictly
     intra-assay 1-cell MMP edges ($\mathcal{M}_1$, 96.55% cut-bond aligned), and **3,860**
     4-compound double-transformation 2-cell plaquettes ($\mathcal{M}_2$, verified
     $\lVert B_1 B_2 \rVert_{\max} = 0.0$).
   - Populates every 0-cell with 8-conformer MMFF94s Boltzmann ensembles and native Fortran
     **`xtb --gfn 2 --alpb water --vfukui`** quantum wavefunctions
     (**17,028 / 17,040** converged, 99.93%).

2. **Stage I - Bi-Lipschitz Molecular Encoder & $O(d)$ Cellular Sheaf Cohomology:**
   - Combines GraphCliff short–long range locally conditioned gating with closed-form
     **Fourier Sliced-Wasserstein (FSW)** readouts (empirical Bi-Lipschitz distortion
     $C/c = 1.54$, atom permutation invariance $2.38 \times 10^{-7}$).
   - Learns asymmetric $O(d)$ restriction maps via Cayley retraction
     ($\max \lVert F^T F - I \rVert = 4.77 \times 10^{-7}$), an odd-symmetric 1-cochain
     edge flow satisfying Fralish et al.'s DeepDelta Self-Zero and Antisymmetry invariants
     to exact **`0.0000`** by construction, and a gauge-covariant 2-cell plaquette holonomy
     operator $\Omega_c = \delta_{\mathcal{F}}^1(\omega)_c$ modeling Kramer's
     non-additivity $\Delta\Delta y_c$.

3. **Stage II - Geometry-Aware SoM Attention & 5-CYP Kinetics:**
   - Attaches an isoform-conditioned Site-of-Metabolism (SoM) attention head with 41
     CypGEM SMARTS priors, Subgraph Information Bottleneck (SIB) regularization, and
     decoupled substrate/inhibition branches across `CYP3A4`, `CYP2D6`, `CYP2C9`,
     `CYP2C19`, and `CYP1A2`.

4. **Stage III - Causal Multi-Drug PBPK + Friberg Hematopoiesis ODE Engine:**
   - Pure-PyTorch stiffness-bounded RK4 engine with exact piecewise oral dosing,
     hepatic + enterocyte ($F_g$) CYP3A4 MBI/induction, renal transporter competition,
     and 5-compartment Friberg myelosuppression.
   - Verified for exact causal block-triangularity (`max |J_PK_hem| = 0.00`) and
     checkpointed discretise-then-optimise autograd (`<20 MB` RAM) for 1-pass
     gradient-guided counterfactual bioisosteric rescue.

---

## Verified Results

### Stage I: Leak-Free UMAP OOD Fold 0 Benchmark (Both-Out & Compound-Out)

| Model | Both-Out RMSE | Both-Out Cliff RMSE | Both-Out $r$ | Comp-Out RMSE | Inv 1 (Self-Zero) | Inv 2 (Antisym) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ACGCN-mmp (Park 2022) | 0.7579 | 1.5415 | 0.0454 | 0.8295 | 0.0169 | 0.0571 |
| DeepDelta-MLP (Global QM) | 0.7600 | 1.4991 | 0.1325 | 0.8106 | 0.1264 | 0.2499 |
| Standard GIN (2L SumPool) | 0.7606 | 1.5406 | 0.0423 | 0.8285 | 0.0365 | 0.1030 |
| ECFP4 + XGBoost | 0.7616 | 1.5398 | 0.0557 | 0.8090 | 0.0134 | 0.1522 |
| **CliffODE-SheafNet (3L, 50 ep)** | **0.7652** | **1.5218** | **0.0915** | 0.8430 | **0.0000** | **0.0000** |
| Ridge (Global QM Diff) | 0.7650 | 1.5247 | 0.0989 | 0.8327 | 0.0000 | 0.0000 |
| CliffODE-NoSheaf (Ablation) | 0.7721 | 1.5397 | 0.0623 | 0.8223 | 0.0000 | 0.0000 |

*Held-out 2-cell non-additivity ($\Delta\Delta y$) RMSE: **0.7836** (Ep 15) / **0.8064**
(Ep 50) on real ChEMBL non-additivity up to 3.99 log units.*

### Stage II: Balanced 80/20 OOD 5-CYP $\text{p}K_i$ Benchmark

| Isoform | OOD Test $N$ | $\text{p}K_i$ RMSE | $\text{p}K_i$ MAE | Pearson $r$ | GMFE | Within 2-Fold (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CYP3A4 | 550 | 0.7720 | 0.5702 | 0.4717 | 3.717 | 36.5% |
| CYP2D6 | 313 | 0.7128 | 0.5267 | 0.4387 | 3.363 | 40.6% |
| CYP2C9 | 307 | 0.7851 | 0.6096 | 0.3074 | 4.070 | 30.3% |
| CYP2C19 | 154 | 0.7393 | 0.5141 | 0.4015 | 3.267 | 44.8% |
| CYP1A2 | 189 | 0.8359 | 0.6211 | 0.5855 | 4.179 | 36.5% |

### Stage III & Clinical Validation (Experiments 1–3)

#### Figure 1: Hepatic CYP3A4 MBI Recovery ($t_{1/2} = 2.30\text{ d}$) & 7/7 Clinical DDI Cliffs (GMFE = 1.076)
![Experiment 1: CYP3A4 Recovery & Asymmetric DDI Cliffs](results/figures/exp1_cyp_recovery_cliffs.png)

#### Figure 2: 2D Neutropenia Bifurcation Surface (eGFR × Polypharmacy) & 42-Day Friberg Rebound
![Experiment 2: Neutropenia Bifurcation Surface](results/figures/exp2_hematological_cliffs.png)

#### Figure 3: 1-Pass Stage III Autograd ($\rho = 0.9996$) & Counterfactual Single-Atom Bioisosteric Rescue (`0.63` → `3.67 k/µL`)
![Experiment 3: Counterfactual Bioisosteric Rescue](results/figures/exp3_counterfactual_rescue.png)

---

## Repository Structure

```text
HoloPharm/
├── config/
│   └── targets.py                                  # 20-target ChEMBL registry
├── src/
│   ├── curation/
│   │   ├── 01_fetch_chembl.py                      # Two-stage conf=9 ChEMBL fetcher
│   │   ├── 02_landrum_riniker_filter.py            # Two-pillar structural & assay filter
│   │   ├── 03_extract_mmps.py                      # Intra-assay 1-cell MMP extractor
│   │   ├── 04_mine_4cycles.py                      # 2-cell 4-cycle plaquette miner
│   │   ├── 04b_mcs_boundary_aligner.py             # Cut-bond aligner & Guasch LLE controls
│   │   ├── 05_conformer_torsions.py                # 8-conf MMFF94s Boltzmann ensembles
│   │   ├── 06_xtb_quantum_features.py              # Native Fortran GFN2-xTB + ALPB + VFukui
│   │   └── 11_curate_cyp_kinetics.py               # 5-CYP pKi + 15 clinical PBPK anchors
│   ├── topology/
│   │   ├── 07_build_cw_complex.py                  # B1/B2 incidence, Hodge & UMAP/AXV splits
│   │   └── cw_complex.py                           # Reusable PyTorch CW-complex container
│   ├── models/
│   │   ├── 08_bilipschitz_encoder.py               # GraphCliff GINE+Chebyshev + FSW encoder
│   │   ├── 09_sheaf_operators.py                   # Cayley O(d) sheaf & 2-cell holonomy
│   │   ├── 10_train_sheaf_cliff.py                 # End-to-end Stage I training
│   │   ├── 10b_benchmark_baselines_and_ablation.py # 7-model OOD baseline & ablation suite
│   │   ├── cyp_kinetics_head.py                    # Stage II SoM + decoupled kinetics module
│   │   └── 12_kinetic_parameter_head.py            # Stage II balanced 80/20 OOD training
│   ├── dynamics/
│   │   ├── pbpk_ode.py                             # Multi-drug PBPK + Fg + 5-CYP MBI/induction
│   │   ├── friberg_ode.py                          # Coupled 5-compartment Friberg hematopoiesis
│   │   └── bifurcation_analyzer.py                 # Functorch Jacobian & cliff detector
│   └── experiments/
│       ├── 16_exp1_cyp_recovery_cliffs.py          # Exp 1: CYP3A4 recovery & 7 DDI cliffs
│       ├── 17_exp2_hematological_cliffs.py         # Exp 2: 2D eGFR * Polypharmacy surface
│       ├── 18_exp3_counterfactual_rescue.py        # Exp 3: 1-pass gradient bioisosteric rescue
│       └── 19_polish_figures.py                    # 300-DPI publication figure export
└── results/
    ├── stage1_sheaf_benchmark.csv
    ├── stage2_cyp_kinetics_benchmark.csv
    ├── exp1_cyp_recovery_cliffs.csv
    ├── exp2_hematological_cliffs.csv
    ├── exp3_counterfactual_rescue.csv
    └── figures/
        ├── exp1_cyp_recovery_cliffs.png
        ├── exp2_hematological_cliffs.png
        └── exp3_counterfactual_rescue.png
```

---

## Reproduction Commands

```bash
# 1. Environment setup
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/rdkit/mmpdb.git

# 2. Data Curation, 3D Conformers & Native GFN2-xTB Stalks
python src/curation/01_fetch_chembl.py
python src/curation/02_landrum_riniker_filter.py
python src/curation/03_extract_mmps.py
python src/curation/04_mine_4cycles.py
python src/curation/04b_mcs_boundary_aligner.py
python src/curation/05_conformer_torsions.py
python src/curation/06_xtb_quantum_features.py

# 3. Stage I CW Complex, Verification & OOD Benchmarks
python src/topology/07_build_cw_complex.py
python src/models/08_bilipschitz_encoder.py
python src/models/09_sheaf_operators.py
python src/models/10_train_sheaf_cliff.py
python src/models/10b_benchmark_baselines_and_ablation.py

# 4. Stage II 5-CYP Kinetics
python src/curation/11_curate_cyp_kinetics.py
python src/models/12_kinetic_parameter_head.py

# 5. Stage III ODE & Bifurcation Verification
python src/dynamics/pbpk_ode.py
python src/dynamics/friberg_ode.py
python src/dynamics/bifurcation_analyzer.py

# 6. Clinical Validation, Counterfactual Rescue & 300-DPI Figures
python src/experiments/16_exp1_cyp_recovery_cliffs.py
python src/experiments/17_exp2_hematological_cliffs.py
python src/experiments/18_exp3_counterfactual_rescue.py
python src/experiments/19_polish_figures.py
```

---

## Scope & Limitations

1. **Stage I Multi-Target Ceiling:** All 7 ligand-only models plateau at
   $r \approx 0.04$–$0.13$ across 19 unconditioned protein targets; adding
   protein/target embeddings (e.g., ESM-2) is left for future work.

2. **Stage II Supervision:** Public ChEMBL provides large-scale quantitative
   $\text{p}K_i$ but not $K_m$, $V_{\max}$, $K_{I,\text{half}}$, $k_{\text{inact}}$;
   Stage III clinical validation uses curated physiological anchors while Stage II
   supplies relative $\Delta\text{p}K_i$ shifts for counterfactual edits.

3. **Saturated Covalent MBI Boundary:** Experiment 3 demonstrates that 1-log
   single-atom edits rescue reversible competitive CYP3A4 perpetrators
   (0.63 → 3.67 k/µL), whereas saturated covalent boosters
   (e.g., Ritonavir, $k_{\text{inact}}/k_{\text{deg}} > 1{,}100\times$)
   require mechanism-level scaffold changes.

---

## Author

Rohan Biswas · [Portfolio](https://rohan-biswas-portfolio.vercel.app/) · [GitHub](https://github.com/RohanBiswas67/)