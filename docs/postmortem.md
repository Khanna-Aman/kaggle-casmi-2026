# Post-Mortem: Four Structural Lessons From Enveda CASMI 2026

Enveda CASMI 2026 closed on 14 December 2026 with `7,424` teams. Our official standing (`#1,899`, Private `0.370`, no medal) sits in sharp contrast to our unselected `thu-s2` submission (`59625536`: Private **`0.376`**, `#582`, top `7.8%` Bronze) and our clean-room `thu-s5` submission (`59625577`: Public `0.508` → Private **`0.366`**, beating the `0.531` public fork's `0.364`).

This post-mortem separates **what worked scientifically** from **the decision errors that prevented a medal and limited us from Gold (`0.433`)**.

---

## 1. Misdiagnosing a Public-LB Mirage as an Offline-CV Inversion

- **What happened:** Between 9–11 December, our clean NP-leak-free offline benchmarks (`CV3`, `NP139`, `NPex121`) monotonically favored loosening `C2 k-of-n` consensus Rank-1 overrides (`unanimous → k=0.72 → k=0.62`, lifting `NP139` `0.4330 → 0.4462 → 0.4654` and `NPex121` `0.3596 → 0.3996 → 0.4368` with `84–100%` precision). When live Public LB moved downward (`0.531 → 0.529 → 0.528 → 0.523 → 0.515`), we concluded that offline spectral models were breaking strong public-prior Rank-1 hits and shut down the track.
- **Why that conclusion was wrong:** Public test contained only `~124` molecules, disproportionately populated by well-documented molecules where public popularity priors excelled (`0.531`). Dropping from `0.531` to `0.528` (`−0.003`) or `0.523` (`−0.008`) was just `~1–2` molecules. On the `~276`-molecule harder Private split, popularity priors collapsed **`−0.167`** (`0.531 → 0.364`), while our NP-clean `MIST-NP + DreaMS-NP + C2` runs gained **`+0.011..+0.012`** (`0.375–0.376`, Bronze).
- **Independent corroboration:** Post-close Gold-zone forum debriefs (Topic `#768066`) reported the exact same Public-to-Private inversion — four `0.561` Public models fell to `0.421` Private (missing Gold `0.433`), while two set-aside lower-Public models (`0.544`, `0.542`) hit `0.438` Private Gold.
- **Permanent engineering rule:** On any competition with `N_public < 200`, translate every Public delta into item counts (`casmi26 delta-items`) and **never kill a leak-free CV gain over a 1–2 item Public dip**.

---

## 2. Final-2 Pick Discipline (The Anti-Twin Rule)

- **What happened:** Missing the manual selection cutoff allowed Kaggle's auto-selector to pick our two highest-Public runs (`59836127` and `59836118`), both `0.532` variants of the same public plateau base (`0.370` Private).
- **The cost:** Both picks landed identically in an `871`-team tie block (`#1,166..#2,036`), leaving four Bronze-zone submissions (`0.376`, `0.375`, `0.375`, `0.374`) unselected on the shelf.
- **Permanent engineering rule:** Lock Final-2 selections **at least 12 hours before close** and enforce `casmi26 check-picks`:
  - **Pick 1:** Best validated ensemble / LB anchor.
  - **Pick 2:** Strongest **orthogonal, leak-free offline-CV** submission — *never* a near-twin of Pick 1, even when Public LB trails by `0.004–0.015`.

---

## 3. Why the Gap to Gold (`0.433`) and `#1` (`0.509`) Was Structural, Not Hyperparameter Tuning

Even our best Private submission (`0.376`) trailed Gold (`0.433`) by `−0.057` and `#1` (`0.509`) by `−0.133`. Comparing Public-to-Private drops reveals the root cause:

| System | Public | Private | Shift (`Priv − Pub`) |
|---|---:|---:|---:|
| `#1` (`MarvinTMB`) | `0.595` | `0.509` | **`−0.086`** |
| Gold cutoff (`#24`) | `0.556` | `0.433` | `−0.123` |
| Our 100% Clean-Room `thu-s5` | `0.508` | `0.366` | `−0.142` |
| Our `thu-s3` (`MIST-NP + C2 k=0.62`) | `0.523` | `0.375` | `−0.148` |
| `0.531` public-fork PB (`59543182`) | `0.531` | `0.364` | **`−0.167`** |

Two structural factors explain the `+0.06..+0.13` Gold chasm:
1. **Candidate retrieval (`list membership`) over fixed-list reranking:** Early Gold-zone write-ups (`#768066`) reported that **`~75%` (`+0.0325` of `+0.0434` MRR@25)** came from expanding candidate retrieval (top-250 same-formula molecules from an enlarged natural-product/PubChem index before reranking, with guarded admission `leader ≥ 0.78`, margin `≥ +0.25`). By spending ~55 of 77 submissions patching an 8.5-hour public reranking fork, we inherited its fixed candidate ceiling and runtime bottleneck instead of owning a fast end-to-end retrieval + reranking pipeline from Day 3.
2. **Naive external recall vs. surgical `KEEP_TOP5`:** When we attempted late external COCONUT/analog retrieval in Sun Wave 1, inserting `4–6` outsiders at Ranks `2–5` with an artificial prior bonus displaced true Ranks `2–4` (`−0.004` Public, `−0.009` Private to `0.361`). Moving external recall to `KEEP_TOP5` (`Rank 6+`, `0` bonus, `>= 4`-model consensus in `Mon-M4`) fixed the flooding (`0.370` Private), demonstrating that external retrieval must be scored end-to-end inside a clean candidate generator rather than bolted onto top slots of a finished list.

---

## 4. Verified Engineering Wins Worth Carrying Forward

1. **Zero-`enveda-180` natural-product curation (`training/np_clean_sampling.py`):** Catching synthetic-domain `QTOF` token poisoning (`−0.003` LB) and removing `enveda-180` unlocked consistent offline and Private gains across `MIST-NP`, `DreaMS-NP`, `FIORA-NP`, and `L1 Peak-IDF`.
2. **Exact Tarjan bridge-tree cleavage (`src/casmi26/cleavage.py`):** Delivered $10\text{–}40\times$ faster 0/1/2-bond heavy-atom fragmentation with exact parity to brute-force $O(E^2)$ enumeration.
3. **Gate-4 `fp32` precision audits (`src/casmi26/audit.py`):** Caught silent `bf16` gradient collapse on both PyG RGCNConv (`0.529`) and Graphormer (`0.4112`), preventing wasted H100 training cycles.
4. **Kaggle operational hygiene:** Keeping `dataset_sources ≤ 31` eliminated `7.5–8.5 h` silent worker queue stalls (`< 20 min` commit runs), and explicit `weights_only=True` + train/serve feature parity checks eliminated silent fallback failures.
