# Complete Experiment & Submission Results

All leaderboard numbers below come directly from the official Kaggle API pull on **15 December 2026** (`data/submissions_ledger.csv` and `data/private_lb_cutoffs.json`).

---

## 1. Finalized Private Leaderboard Cutoffs (`N = 7,424` Teams)

| Tier / Position | Private Rank | Private MRR@25 | Public Reference | Public → Private Shift |
|---|---:|---:|---:|---:|
| `#1` (`MarvinTMB`) | #1 / 7,424 | **0.509** | `0.595` (Public `#1`) | `−0.086` |
| `#2` (`Ignis in Specu`) | #2 | **0.486** | — | — |
| `#3` (`Camaro`) | #3 | **0.473** | — | — |
| `#5` | #5 | **0.463** | — | — |
| `#10` | #10 | **0.449** | — | — |
| **Gold cutoff** (`CHU1PC`) | #24 (`10 + ⌊7424/500⌋`) | **0.433** | `0.556` (Public `#24`) | `−0.123` |
| **Silver cutoff** (`MTADA`) | #371 (top 5%) | **0.382** | `0.535` (Public `#371`) | `−0.153` |
| **Bronze cutoff** (`Mahzaib`) | #742 (top 10%) | **0.374** | `0.532` (Public `#742`) | `−0.158` |
| **Best unselected (`59625536` `thu-s2`)** | **#582–#623 (top 7.8%)** | **0.376** | `0.528` | `−0.152` |
| **Official selected (`59836127` / `59836118`)** | **#1,899 (top 25.58%)** | **0.370** | `0.532` (Public `#1,852`) | `−0.162` |

---

## 2. Public vs. Private Correlation Across All 74 Scored Submissions

| Subset | `n` | Spearman `ρ` | Two-sided `p`-value | Interpretation |
|---|---:|---:|---:|---|
| All scored submissions | 74 | `+0.5209` | `2.0 × 10⁻⁶` | Driven largely by early low-score probes (`0.152–0.293`) vs mature stacks (`0.500–0.532`) |
| Competitive subset (`pub ≥ 0.500`) | 66 | **`+0.3355`** | `0.0059` | Weak rank agreement once inside the competitive band |
| High-public subset (`pub ≥ 0.515`) | 49 | **`+0.3570`** | `0.0118` | Top Public scores (`0.531–0.532`) lagged `0.523–0.528` NP-clean C2 runs on Private |

---

## 3. Top & Diagnostic Submissions (Full Attribution)

| Submission ID | Date (UTC) | Arm / Architecture | Public | Private | Priv − Pub | Private Standing | Outcome |
|---|---|---|---:|---:|---:|---|---|
| **`59625536`** | 2026-12-10 | **`thu-s2 v2` (`8P + MIST-NP + C2 k=0.72`)** | 0.528 | **0.376** | `−0.152` | **`#582–#623` (Bronze, 7.8%)** | **Best Private (`+0.012` over `0.531` fork `0.364`)** |
| **`59625556`** | 2026-12-10 | **`thu-s3` (`9P + MIST-NP + C2 k=0.62`)** | 0.523 | **0.375** | `−0.148` | **`#624–#724` (Bronze, 8.4%)** | **Tied #2 Private (vindicated offline CV)** |
| **`59676268`** | 2026-12-11 | **`fri-s1` (`thu-s3 + DreaMS-NP vote, k=0.62`)** | 0.523 | **0.375** | `−0.148` | **`#624–#724` (Bronze, 8.4%)** | **Tied #2 Private** |
| **`59676253`** | 2026-12-11 | **`fri-s2` (`thu-s2 + DreaMS-NP vote, k=0.72`)** | 0.528 | **0.374** | `−0.154` | **`#725–#790` (Bronze line)** | **#4 Private** |
| `59625566` | 2026-12-10 | `thu-s4` (`9P + MIST-NP + C2 k=0.72 + free_r1 0.14`) | 0.515 | **0.373** | `−0.142` | `#791–#874` (10.7%) | `+0.003` over `0.532` despite `−0.017` lower Public |
| `59576838` | 2026-12-09 | `wed-s1` (`0.531 + FIORA-OS ZS + L1 Peak-IDF + C2`) | 0.531 | **0.372** | `−0.159` | `#875–#1,028` (11.8%) | Clean neural C2 lifted Private `+0.008` over `59543182` |
| `59576844` | 2026-12-09 | `wed-s2` (`wed-s1 + 8P 35-ckpt 5-Fam FP32`) | 0.531 | **0.372** | `−0.159` | `#875–#1,028` | Held `+0.008` Private cleanly |
| `59576981` | 2026-12-09 | `wed-s3` (`wed-s2 + P2A-v4 Class-3 live parity`) | 0.531 | **0.372** | `−0.159` | `#875–#1,028` | Verified `0` parity regression |
| `59836127` | 2026-12-14 | **SELECTED:** `Mon-M2` (`0.532 + DreaMS-lib τ=0.90/0.95`) | **0.532** | 0.370 | `−0.162` | **`#1,899` (Official)** | Auto-selected twin inside `871`-team tie block |
| `59836118` | 2026-12-14 | **SELECTED:** `Mon-M1` (`0.532` public control) | **0.532** | 0.370 | `−0.162` | `#1,166–#2,036` | Auto-selected twin |
| `59836144` | 2026-12-14 | `Mon-M4` (`0.532 + 6-model RRF + KEEP_TOP5 COCONUT`) | 0.531 | 0.370 | `−0.161` | `#1,166–#2,036` | `KEEP_TOP5` eliminated `−0.009` Sun W1 flooding drop |
| `59625582` | 2026-12-10 | `thu-s1 v2` (`8P + FIORA-NP + GL-NP unanimous C2`) | 0.529 | 0.368 | `−0.161` | `#2,100+` | Unanimous C2 left `+0.008` on table vs `k=0.72` |
| **`59625577`** | 2026-12-10 | **`thu-s5` (100% Clean-Room, `0` public-fork code)** | 0.508 | **0.366** | **`−0.142`** | `#2,100+` | **Beat `0.531` public fork (`0.364`) on Private!** |
| `59543182` | 2026-12-08 | `t531-s3` (Clean `0.531` public-fork PB) | 0.531 | **0.364** | **`−0.167`** | `#2,100+` | Severe Private domain-shift cliff |
| `59796639–535` | 2026-12-13 | `Sun-W1` (`W1-1..W1-5`: unconditional R2–5 recall) | 0.527–0.530 | **0.361–0.365** | `−0.164..−0.169` | `#2,100+` | R2–5 outsider flooding hurt both Public and Private |
| `58956230` | 2026-11-26 | `v3-own-cc-mf` (pure CPU clean-room calibration) | 0.293 | 0.283 | **`−0.010`** | calibration probe | Nearly zero domain shift without public popularity priors |

---

## 4. Chronological Wave Summary (All 14 Waves)

Generated directly via `casmi26 summary`:

| Wave | Submissions | Best Public | Best Private | Mean `(Priv − Pub)` | Bronze-Zone Hits |
|---|---:|---:|---:|---:|---:|
| `Nov-Baseline (Nov 22-25)` | 6 | 0.500 | 0.367 | `−0.135` | 0 |
| `CleanRoom-v3-Probe (Nov 25-26)` | 5 | 0.293 | 0.283 | **`−0.004`** | 0 |
| `Early-Dec (Dec 01-03)` | 10 | 0.514 | 0.365 | `−0.146` | 0 |
| `Thu-Stage9b (Dec 04)` | 5 | 0.524 | 0.365 | `−0.155` | 0 |
| `Sat-TailOnly (Dec 05)` | 4 | 0.521 | 0.368 | `−0.157` | 0 |
| `Sun-3Pillar (Dec 06)` | 5 | 0.525 | 0.366 | `−0.161` | 0 |
| `Mon-FIORA-GL (Dec 07)` | 5 | 0.526 | 0.365 | `−0.160` | 0 |
| `Tue-531-Base (Dec 08)` | 4 | 0.531 | 0.369 | `−0.160` | 0 |
| `Wed-C2-Neural (Dec 09)` | 5 | 0.531 | 0.372 | `−0.159` | 0 |
| **`Thu-MIST-NP-C2 (Dec 10)`** | **5** | **0.529** | **0.376** | **`−0.149`** | **2** |
| **`Fri-DreaMS-NP (Dec 11)`** | **5** | **0.531** | **0.375** | **`−0.147`** | **2** |
| `Sat-Hedge (Dec 12)` | 5 | 0.531 | 0.366 | `−0.165` | 0 |
| `Sun-W1 (Dec 13)` | 5 | 0.530 | 0.365 | `−0.166` | 0 |
| `Mon-W2 (Dec 14)` | 5 | 0.532 | 0.370 | `−0.162` | 0 |
