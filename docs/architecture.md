# System Architecture & Algorithmic Deep Dive

This document details the original evaluation infrastructure, algorithmic chemistry modules, neural architectures, and safety audits developed for **Enveda CASMI 2026**.

---

## 1. Exact Competition Metric (`src/casmi26/metric.py`)

Enveda CASMI 2026 scores top-25 ranked candidate SMILES lists per molecule using **Mean Reciprocal Rank at 25 (MRR@25)** under connectivity equivalence:

1. Parse SMILES with RDKit and strip all stereochemistry (`Chem.RemoveStereochemistry(mol)`).
2. Canonicalize tautomers via `rdMolStandardize.TautomerEnumerator().Canonicalize(mol)`.
3. Extract the 14-character connectivity block `Chem.MolToInchiKey(canon_mol)[:14]`.
4. Pre-gate candidate comparisons on exact heavy-atom elemental counts (excluding H) before invoking tautomer enumeration, reducing evaluation latency while preserving 100% mathematical parity with the official Kaggle metric.
5. Score paired system deltas via seeded within-molecule paired bootstrap (`paired_bootstrap_delta`) and translate scalar MRR deltas into equivalent molecule flips on small splits (`translate_delta_to_items`: on Public `N ≈ 124`, `ΔMRR = −0.004` corresponds to just `~1` Rank-1 hit slipping to Rank 2).

---

## 2. Three-Tier Zero-Leakage Validation & Synthetic-Domain Audit (`src/casmi26/cv.py`)

Early local experiments showed severe optimism (`CV ~0.53` vs `LB 0.255`) whenever stereoisomers, tautomers, or scaffold-mates crossed train/validation boundaries or when documentation priors leaked popularity information from well-studied libraries.

### Three-Tier timsTOF Benchmark Design (`1,500` Molecules)
- **Tier 1 (`Tier1_PubSpec`, 225 mols):** Public reference spectral hits (`125` `enveda-np-examples` + `100` `enveda-180 ∩ public_lib`), testing spectral library matching under realistic multi-scan bags.
- **Tier 2 (`Tier2_KnownNoSpec`, 900 mols):** Known structures whose spectra are **completely purged from all 11 reference libraries**, split into `450` public-known structures and `450` whole-scaffold held-out `enveda-180` structures.
- **Tier 3 (`Tier3_TrueNovel`, 375 mols):** True novel scaffolds purged from both reference spectral libraries and the structural candidate pool.
- **Scaffold Buffer (`fold = -2`):** In `assign_scaffold_grouped_folds`, any non-validation molecule sharing a Bemis–Murcko scaffold with held-out novel-scaffold tiers receives `fold = -2` and is permanently excluded from training folds `0..4`. `verify_zero_leakage` enforces zero `metric_ik14` and zero `murcko_scaffold` cross-contamination.

### Synthetic `enveda-180` / `QTOF` Domain-Token Poisoning
Crosstabbing `ingest_lib × instrument_type` (`audit_source_instrument_leakage`) uncovered a critical structural trap: `>99%` of training `timsTOF` spectra (`1,153,785` rows) came from synthetic `enveda-180` (`0 / 182,941` COCONUT overlap), leaving only `1,184` host natural-product spectra (`250` molecules in `enveda-np-examples`) as authentic natural-product timsTOF data.

Fine-tuning forward simulators (`GLACIER` and `FIORA`) with `2×`-oversampled `enveda-180` mapped onto the test-time `instr="QTOF"` conditioning token improved in-domain validation yet **regressed live LB by `−0.003`** (`59464406`). Restricting fine-tuning to `0% enveda-180` real natural-product libraries (`training/np_clean_sampling.py`: `QTOF = {riken, msdial, enveda-np-examples}`, `Orbitrap = other public NP libraries`) eliminated this domain-token poisoning.

---

## 3. Exact 0/1/2-Bond Cleavage via Tarjan Bridge-Tree + Ring-Block Bitmask BFS (`src/casmi26/cleavage.py`)

Naive enumeration of all 1- and 2-bond heavy-atom cleavages for a molecule with $E$ bonds requires $O(E^2)$ graph traversals over all $V$ atoms. For large natural products ($40\text{–}90$ heavy atoms) scored across 25–50 same-formula isomers per spectrum, brute-force cleavage becomes a serving bottleneck.

`enumerate_graph_cleavages` achieves **100% mathematical parity with brute-force $O(E^2)$ edge removal** while running $10\text{–}40\times$ faster in pure Python:

1. **Iterative Tarjan Bridge Decomposition:** Finds every bridge edge $e$ in $O(V + E)$ time along with its exact subtree mass `sub_m[u]` and ancestor/descendant bitmask `sub_mask[u]`.
   - **1-bond cuts (Level 1):** Every bridge $e$ splits its connected component of mass $M_c$ into `(sub_m[u], M_c - sub_m[u])`. Non-bridge (ring) single-bond cuts leave the graph connected and generate no new mass fragments.
   - **2-bridge cuts (Level 2, Case A):** For any pair of bridges $(i, j)$ in the same connected component, bitwise overlap `mki & mkj` determines in $O(1)$ time whether one subtree is nested inside the other (`abs(mi - mj)`) or disjoint (`M_c - mi - mj`).
2. **2-Edge-Connected Ring-Block Contraction (Level 2, Case B):** Removing all bridges partitions the graph into 2-edge-connected ring blocks. Every acyclic side-chain attached to ring atom $u$ across a bridge is contracted directly onto `w_eff[u]`. Inside each compact ring block ($k_n \ll V$), removing any pair of internal edges $(e_i, e_j)$ is evaluated via a bit-parallel integer BFS (`lsb = f & -f`) with zero heap allocations.

Fragment masses are then weighted by polarity-specific **non-`enveda-180` Peak-IDF & Neutral-Loss-IDF** (`fit_peak_idf_table`, `lookup_idf_weights`) and aggregated via pairwise antisymmetric differential-peak margins (`score_differential_peaks`), emphasizing rare diagnostic fragments that distinguish same-formula regioisomers.

---

## 4. Calibrated `C2 k-of-n` Consensus Rank-1 Gate (`src/casmi26/consensus.py`)

Under MRR@25, Rank 1 carries a steep asymmetric cliff: demoting a true Rank-1 hit to Rank 2 loses `−0.50` reciprocal rank, whereas correcting a wrong Rank-1 prediction gains `+0.50..+0.96`. Uncalibrated Rank-1 swaps catastrophically degrade MRR@25 (`0.495 → 0.459` in early experiments).

`run_c2_consensus_gate` enforces five simultaneous guards before overriding Rank 1:
1. **Spectral library shield:** Lists with best library similarity `lib_max >= 0.825` are immutable.
2. **Same-formula isomer constraint:** Only challengers with identical molecular formula (`formula(c) == formula(lead)`) and distinct connectivity (`ik14(c) != ik14(lead)`) can challenge Rank 1.
3. **Minimum active coverage:** Requires `n_active >= min_active_judges` finite scoring families for both leader and challenger.
4. **`k-of-n` directional consensus:** Requires at least $\max(\text{min\_votes}, \lceil k \cdot n_{\text{active}} \rceil)$ independent paradigms to satisfy `score(c) > score(lead)`.
5. **Weighted z-score margin & global cap:** Within-list clipped z-score margin $\sum_j w_j (z_j(c) - z_j(\text{lead})) / \sum_j w_j \ge m_{\text{floor}}$, ranked globally across all molecules and capped at `max_swaps`.

On the Private split, calibrating `k = 0.72` (`thu-s2`) and `k = 0.62` (`thu-s3`, `fri-s1`) lifted Private MRR@25 by **`+0.011..+0.012`** over the `0.531` public fork (`0.364 → 0.376 / 0.375`), clearing the Bronze cutoff (`0.374`).

---

## 5. Weight-Normalized `0.75*z + 0.25*RRF(k=4)` Fusion & `KEEP_TOP5` (`src/casmi26/fusion.py`)

- **Strict weight normalization (`sum(w) == 1.0`):** Earlier unnormalized fusion (`sum = 1.35`) broke `0 == 0` tie contracts and dropped `−0.010` LB (`0.513 → 0.503`). `fuse_z_rrf_tail` normalizes active model weights strictly to `1.0`, blends outlier-damped clipped z-scores (`0.75`) with centered small-offset Reciprocal Rank Fusion (`0.25`, $k = 4$), and asserts exact immutability of the top `lock_top_k` slots.
- **Surgical `KEEP_TOP5` recall (`inject_keep_top5_candidates`):** Across three independent live submissions (`59799329`, `59796639`, `59812535`), injecting `4–6` unprioritized external recall candidates into Ranks `2–5` with a `+0.10..+0.25` prior bonus lost `−0.004` Public and `−0.009` Private (`0.361`). Enforcing `artificial_prior_bonus == 0.0`, requiring `>= 4`-model positive consensus, and placing admissions strictly at `Rank 6+` (or `Rank 4+` above `650 Da` where reference coverage drops) completely eliminated the Private regression (`0.361 → 0.370` in `Mon-M4`).

---

## 6. Clean-Room Neural Architectures (`models/`) & Gate-4 Precision Audits (`src/casmi26/audit.py`)

### Original Multi-Family Encoders (`models/`)
1. **`SpecTransformerDualEncoder` (`models/spec_transformer.py`):** Instrument-free hierarchical Peak-Set Transformer (continuous multi-scale Fourier mass embeddings down to `0.005 Da` on fragment m/z and neutral loss) → Cross-Scan / Cross-Polarity Transformer over multi-CE scan bags, trained with mass-window hard-negative InfoNCE + 4,264-bit multi-FP + elemental regression.
2. **`SubformulaCNNDualEncoder` (`models/subformula_cnn.py`):** Orthogonal 10-channel multi-resolution (`0.1 Da` fine + `1.0 Da` coarse) Dilated 1D-CNN + Squeeze-and-Excitation Neutral-Loss ResNet with vectorized `scatter_reduce_` bag binning.
3. **`GNNDualEncoderModel` (`models/gnn_mol.py`):** Pure-PyTorch 5-layer residual `GINEConv` 2D molecular graph encoder (38-d atom features, 14-d bond features, global mean + attention pooling, zero PyG dependency) designed to break Morgan-fingerprint bit-collision blind spots on regioisomers.

### Gate-4 Mixed-Precision & Serving Parity Audits (`src/casmi26/audit.py`)
- **`check_gradient_precision_cosine`:** During H100 fine-tuning, `bf16` autocast silently degraded gradient cosine against exact `fp32` to **`0.529`** on `FIORA-OS` (10-layer RGCNConv) and **`0.4112`** on `GLACIER` (Graphormer). Locking `fp32` restored `cos = 1.000` and gained `+0.0154` / `+0.0157` on `CV3`.
- **`audit_train_serve_parity`:** Catches feature wiring bugs where neural encoder features are active during OOF training but silently zeroed at serving time (which cost `−0.002` LB in `mon-s3` before live verification fixed it).
- **`audit_dataset_sources`:** Flags Kaggle kernels attaching `> 31` `dataset_sources`, which empirically triggered `7.5–8.5 h` silent queue stalls vs `< 20 min` runtime at `≤ 31`.
- **`audit_pick_pair`:** Programmatically enforces the **Anti-Twin Pick-2 Rule**, flagging identical-track or high-agreement (`≥ 97%`) submission pairs when Public split size is small (`N < 200`).
