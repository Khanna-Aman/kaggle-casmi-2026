# Molecule Identification from Mass Spectra: Enveda CASMI 2026

**Official finish: #1,847 of 7,275 teams (top 25.4%, Private MRR@25 0.370) after auto-selecting twin 0.532 public-plateau runs, while four unselected clean-CV consensus runs cleared the Bronze medal line (0.374), peaking at 0.376 (#582 at the close, top 7.8%).**

[![CI](https://github.com/Khanna-Aman/kaggle-casmi-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/Khanna-Aman/kaggle-casmi-2026/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/shakeup-dark.png">
  <img alt="Public versus Private MRR@25 across all 66 competitive submissions in Enveda CASMI 2026. Four unselected NP-clean C2 consensus submissions cleared the 0.374 Bronze cutoff (peaking at 0.376, #582/7,424), while the auto-selected 0.532 public twins fell to 0.370 (#1,899)." src="docs/assets/shakeup-light.png">
</picture>

> My entry and post-close engineering case study for [Enveda CASMI 2026: Molecule Identification from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (ended 14 December 2026 UTC). Independent participant work, not affiliated with or endorsed by Enveda or Kaggle.

## In short

- **Task:** identify ~400 unknown natural-product molecules from tandem mass spectra (MS/MS, timsTOF) by outputting up to 25 ranked SMILES candidates per molecule, scored by **MRR@25** on stereochemistry-stripped, tautomer-canonicalized `InChIKey[:14]` connectivity.
- **Official result:** Public `0.532` (`#1,852 / 7,425`) → Final Private **`0.370`** (`#1,847 / 7,275`, top `25.4%`, no medal). That is the standing on 28 December 2026; at the close it was `#1,899 / 7,424`, before 149 teams left the board. All other ranks and cutoffs on this page are from the close. Kaggle auto-selected two nearly identical `0.532` public-plateau submissions (`59836127` and `59836118`), placing them inside an `871`-team public-copy tie block (`#1,166..#2,036`). Final cutoffs: `#1 = 0.509`, Gold `#24 = 0.433`, Silver `#371 = 0.382`, Bronze `#742 = 0.374`.
- **What the Private LB revealed:** across all `74` scored submissions (`77` total, `0` errors), Public-vs-Private rank correlation among competitive runs (`pub ≥ 0.500`, `n = 66`) was only **`Spearman ρ = +0.3355` (`p = 0.0059`)**. Four **unselected** NP-clean consensus submissions (`MIST-NP` + `DreaMS-NP` + `C2 k-of-n` Rank-1 gate) cleared the `0.374` Bronze cutoff:
  - `59625536` (`thu-s2`, `C2 k = 0.72`): `0.528` Public → **`0.376` Private** (**`#582–#623 / 7,424`, top `7.8%`, Bronze**, `+0.012` over the `0.531` public-fork PB `0.364`).
  - `59625556` (`thu-s3`, `C2 k = 0.62`) and `59676268` (`fri-s1`, `+DreaMS-NP`): `0.523` Public → **`0.375` Private** (**`#624–#724`, Bronze**).
  - `59676253` (`fri-s2`, `k = 0.72 + DreaMS-NP`): `0.528` Public → **`0.374` Private** (**Bronze line**).
  - Even `59625577` (`thu-s5`, **100% clean-room** with zero public-fork code, `0.508` Public) hit **`0.366` Private**, beating the `0.531` public-fork baseline (`0.364`) despite trailing it by `−0.023` on Public.
- **The mirror lesson to [`kaggle-credit-card-fraud`](https://github.com/Khanna-Aman/kaggle-credit-card-fraud):** in Playground S6E11, trusting cross-validation over a noisy public board gained `+837` places into the top `2.7%`. Here, *distrusting* clean offline CV because of a `1–2` molecule dip on a tiny `N ≈ 124` easy public split cost a `#582` Bronze medal.

## Why the tiny Public split inverted clean CV

CASMI's public leaderboard covered `31%` of ~400 molecules (`N ≈ 124`). At MRR@25, **`0.001 ≈ 0.12` reciprocal-rank units** — losing a single Rank-1 hit to Rank 2 drops Public LB by `−0.5 / 124 ≈ −0.004`.

On 10 December, loosening the `C2 k-of-n` multi-family Rank-1 consensus threshold improved all three leak-free natural-product validation benches (`CV3`, `NP139`, `NPex121`) strongly, yet dropped Public LB monotonically (`0.529 → 0.528 → 0.523 → 0.515`). Misreading that 2-molecule dip as an offline-CV failure, we abandoned the NP-clean consensus track and retreated to `0.531`/`0.532` public-fork variants. On the harder Private split (`N ≈ 276`, where the `0.531` public fork suffered a `−0.167` cliff to `0.364`), **Private LB tracked offline `NP139` and `NPex121` peak-for-peak**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cv_vindication-dark.png">
  <img alt="Three-panel plot comparing Clean Offline CV (NP139 and NPex121), Tiny Public LB (~124 molecules), and Final Private LB (~276 molecules) across the four C2 Rank-1 consensus thresholds. Offline CV and Private LB both peak at k=0.72 and k=0.62 (Bronze), while tiny Public LB drops monotonically." src="docs/assets/cv_vindication-light.png">
</picture>

| Arm (Submission ID) | C2 `k` threshold | Offline `CV3` | Offline `NP139` | Offline `NPex121` | Public (`~124` mols) | Private (`~276` mols) | Hypothetical Private Standing |
|---|---|---:|---:|---:|---:|---:|---|
| Clean PB baseline (`59543182`) | Rank-1 locked | 0.2590 | 0.4330 | 0.3596 | **0.531** | 0.364 | `#2,100+` (`−0.167` cliff) |
| `thu-s1` (`59625582`) | Unanimous (`1.00`) | 0.2589 | 0.4330 | 0.3596 | 0.529 | 0.368 | `#2,100+` (`+0.004` vs fork) |
| **`thu-s2` (`59625536`)** | **`k = 0.72`** | **0.2761** | **0.4462** | **0.3996** | 0.528 | **0.376** | **`#582–#623` (top `7.8%`, Bronze)** |
| **`thu-s3` (`59625556`)** | **`k = 0.62`** | **0.2966** | **0.4654** | **0.4368** | 0.523 | **0.375** | **`#624–#724` (top `8.4%`, Bronze)** |
| `thu-s4` (`59625566`) | `k = 0.72 + free R1` | — | 0.4546 | 0.4079 | 0.515 | 0.373 | `#791–#874` (`+0.003` over `0.532`) |

## Chronological attribution across 74 scored submissions

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wave_attribution-dark.png">
  <img alt="Horizontal bar chart of best Private MRR@25 and mean Public-to-Private domain shift across 13 competitive submission waves from November 22 to December 14, 2026. Bronze-zone scores peaked on December 10-11 before retreating to public forks." src="docs/assets/wave_attribution-light.png">
</picture>

## What I built vs. what was reused

| Component | Built from scratch in this repository | External / open-source foundations (not redistributed) |
|---|---|---|
| **Evaluation & CV** | Exact `MRR@25` scorer (`metric.py`), paired bootstrap & `1/N` item translator, 3-tier scaffold-buffered leak-free CV (`fold = -2` isolation) & `source × instrument` leakage audit (`cv.py`) | Competition metric specification and public spectral libraries (GNPS, MassBank, MoNA, RIKEN, MS-DIAL, Pluskal, LOTUS, COCONUT) |
| **Algorithmic chemistry** | Iterative Tarjan bridge-tree + 2-edge-connected ring-block bitmask-BFS exact 0/1/2-bond cleavage enumerator (`10–40×` speedup over `O(E^2)`) + non-`enveda-180` Peak-IDF differential isomer scorer (`cleavage.py`) | RDKit molecular graph & tautomer canonicalization |
| **Own neural architectures** | Instrument-invariant `SpecTransformerDualEncoder`, multi-resolution `0.1/1.0 Da` `SubformulaCNNDualEncoder`, and pure-PyTorch `GNNDualEncoderModel` (`models/`) | PyTorch |
| **NP-clean fine-tuning & souping** | Synthetic-free (`0% enveda-180`) `QTOF`/`Orbitrap` domain-token mapping, in-fold pairwise isomer-margin loss (`training/np_clean_sampling.py`), and `float64` `weights_only=True` weight souping (`training/weight_soup.py`) | Open-source chemistry backbones fine-tuned during the competition: FIORA-OS, GLACIER, ICEBERG, MIST, DreaMS, UltraMS |
| **Ranking, gating & audits** | `C2 k-of-n` weighted Rank-1 consensus gate (`consensus.py`), weight-normalized `0.75*z + 0.25*RRF_k4` tail fusion & `KEEP_TOP5` (`Rank 6+`, `0` bonus) recall injector (`fusion.py`), Gate-4 `fp32` gradient-cosine & Anti-Twin Pick-2 audits (`audit.py`) | Public Kaggle candidate/ensemble baselines used as live controls during iterative waves (code & checkpoints strictly excluded from this repo) |

## Pipeline architecture

```mermaid
flowchart LR
    A["MS/MS Spectra +<br/>Candidate Pool"] --> B["Leak-Free 3-Tier CV<br/>(InChIKey-14 + Murcko fold=-2)"]
    B --> C["Source x Instrument Audit<br/>(Exclude synthetic enveda-180)"]
    C --> D["Clean Multi-Family Scorers<br/>SpecFormer / 1D-CNN / MolGNN /<br/>Bridge-Tree Peak-IDF / NP-Clean P3"]
    D --> E["Weight-Normalized Tail Fusion<br/>0.75*z + 0.25*RRF(k=4), sum(w)=1"]
    E --> F["C2 k-of-n Consensus R1 Gate<br/>(lib < 0.825, same-formula isomers)"]
    F --> G["Surgical KEEP_TOP5 Recall<br/>(Rank 6+, 0 bonus, >=4 models)"]
    G --> H["Pre-Submit & Anti-Twin Audit<br/>(Gate-4 FP32, ds<=31, Pick-2 hedge)"]
```

## Quickstart & verification

Requires Python 3.11+ (zero GPU or competition data required for tests, CLI forensics, cleavage enumeration, and chart regeneration).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt
pip install --no-deps -e .

# Run lint, strict type checks, and full deterministic test suite
ruff check src tests scripts models training
mypy src
pytest

# Print post-close shake-up forensics from the verified 77-submission ledger
casmi26 summary

# Audit Final-2 picks under the Anti-Twin rule (flags twin 0.532 picks vs orthogonal Bronze pair)
casmi26 check-picks 59836127 59836118   # exits 1: twin public-plateau picks
casmi26 check-picks 59836127 59625536   # exits 0: validated anchor + clean-CV Bronze hedge

# Enumerate exact 0/1/2-bond neutral cleavage masses for Quercetin
casmi26 cleave "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"

# Translate an MRR@25 delta into equivalent molecule flips on Public (~124) or Private (~276)
casmi26 delta-items -0.004 --n-eval 124

# Regenerate all 6 dark/light README charts from data/submissions_ledger.csv
python scripts/make_charts.py
```

## Repository layout

```text
src/casmi26/
  metric.py                 Official CASMI MRR@25, paired bootstrap CIs, 1/N item translator
  cv.py                     Scaffold-grouped CV with fold=-2 buffer + synthetic-domain audit
  cleavage.py               Tarjan bridge-tree + ring-block bitmask-BFS 0/1/2-bond cleavage + Peak-IDF
  consensus.py              C2 k-of-n weighted multi-family Rank-1 consensus override gate
  fusion.py                 Weight-normalized 0.75*z + 0.25*RRF(k=4) tail fusion + KEEP_TOP5 recall
  audit.py                  Gate-4 FP32 gradient cosine, float64 soup, train/serve parity, Anti-Twin Pick-2
  forensics.py              74-submission shake-up correlations, wave attribution, medal lookup
  __main__.py               CLI entrypoint (`casmi26`)
models/
  spec_transformer.py       Instrument-invariant Peak-Set + Cross-Scan Transformer dual-encoder
  subformula_cnn.py         Multi-resolution 0.1/1.0 Da Dilated 1D-CNN + SE Neutral-Loss ResNet
  gnn_mol.py                Pure-PyTorch GINEConv 2D molecular graph encoder (zero PyG dependency)
training/
  np_clean_sampling.py      Zero-enveda-180 QTOF/Orbitrap mapping + pairwise isomer-margin loss
  weight_soup.py            Safe `weights_only=True` float64 NaN/Inf-checked weight souping
data/
  submissions_ledger.csv    Complete 77-submission Kaggle ledger (74 scored, 0 errors)
  private_lb_cutoffs.json   Finalized 7,424-team Private LB cutoffs & measured 4-point CV ladder
scripts/
  make_charts.py            Deterministic light/dark Matplotlib figure generator
tests/                      Unit, parity (bridge-tree vs brute-force O(E^2)), CLI, and model smoke tests
docs/
  architecture.md           Algorithmic derivations, Gate-4 FP32 precision audit, and system design
  results.md                Complete wave-by-wave attribution and offline benchmark tables
  postmortem.md             Deep scientific post-mortem on CV inversion, P6 recall, and Pick-2 discipline
```

Competition parquet files, raw submissions, trained weights, and third-party public notebooks are intentionally excluded (see [`.gitignore`](.gitignore) and [`SECURITY.md`](SECURITY.md)).

## Key lessons

1. **On tiny public splits (`N ≈ 124`), convert every LB delta to molecule counts before reacting.** Abandoning a clean-CV-positive consensus track over a `1–2` molecule Public dip (`0.531 → 0.528 / 0.523`) cost a `#582` Bronze finish (`0.376` Private).
2. **Enforce Anti-Twin Final-2 selection at least 12 hours before close.** Letting Kaggle auto-select twin `0.532` runs wasted both slots on the same `0.370` tie block; pairing the best validated LB anchor with the strongest leak-free CV run (`casmi26 check-picks`) protects against distribution shift.
3. **Audit `source × instrument` before fine-tuning domain-conditioned models.** Oversampling synthetic `enveda-180` (`0 / 182,941` COCONUT overlap) under the test-time `QTOF` token regressed live LB by `−0.003`; switching to `0% enveda-180` natural-product libraries eliminated the drift.
4. **Gate mixed precision on GNNs and Graphormers (`Gate-4`), and protect Ranks 1–5 against unprioritized recall.** `bf16` silently collapsed gradients on PyG RGCNConv (`cos = 0.529`) and Graphormer (`cos = 0.4112`) until locked to `fp32`; naive Rank 2–5 external candidate insertion hurt both Public (`−0.004`) and Private (`−0.009`) until constrained to `KEEP_TOP5` (`Rank 6+`, `0` bonus).
5. **Candidate pool coverage beats fixed-list reranking.** On the harder Private split, the `0.531` public fork dropped `−0.167` (`0.364`) vs `#1`'s `−0.086` (`0.509`). Early post-close Gold-zone reports confirm that ~75% of the top-end MRR@25 margin comes from clean formula-scoped candidate retrieval before reranking, not tuning weights on a fixed public 25-item list.

See [`docs/postmortem.md`](docs/postmortem.md), [`docs/architecture.md`](docs/architecture.md), and [`docs/results.md`](docs/results.md) for full details.

## Credits & attribution

This work builds on open-source computational mass spectrometry research and public community resources: **FIORA** (Nowatzky et al.), **GLACIER** / **ICEBERG** / **MIST** (Goldman et al.), **DreaMS** (Bushuiev et al.), **UltraMS**, **RDKit**, and open natural-product databases (**COCONUT**, **LOTUS**, **GNPS**, **MassBank**, **MoNA**, **RIKEN**, **MS-DIAL**). No third-party competition notebooks or unverified weights are redistributed in this repository.

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE). Competition datasets and third-party model weights are excluded per competition rules and upstream licenses.
