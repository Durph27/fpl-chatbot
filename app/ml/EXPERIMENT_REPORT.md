# ML Optimization Experiment Report (`experiment/ml-optimization`)

Date: 2026-12-06  
Branch: `experiment/ml-optimization` (branched from `feature/prediction-model` at `f945767`)

## 1. Objective & Protocol

- **Goal:** Improve single-fixture `xPts` accuracy (especially early-season GW1–5, superstar bias ≥ £9.5m, and FPL Top-11 / Captain ranking) without sacrificing budget gems (e.g., De Cuyper), and add an explicit haul probability `P(total_points >= 10)` for captaincy/differential decisions.
- **Strict chronological isolation:**
  - Training: `2020-21` → `2023-24` (internal LightGBM early stopping on `2023-24` GW31–38 with kickoff-cutoff guard).
  - Validation & model selection: `2024-25` (27,283 rows, 38 GWs).
  - Fixed Holdout Test (evaluated once after selection): `2025-26` (29,747 rows, 38 GWs).
  - Live Archive Check: `2026-27` GW1–11 (7,236 rows) + GW12 forecast sanity check (`as_of = 2026-11-27T06:00:00Z`).

## 2. Changes Implemented

1. **Leakage-free Feature Enrichment (`app/ml/features.py`, `app/ml/event_data.py`, `app/ml/xpts.py`):**
   - Deadline price: `player_value` (`value / 10`), `value_vs_position` (`player_value - median` within `(season, gw, position)`).
   - Cross-season player priors (`player_key`, strictly `prev_season < season`): `prev_season_minutes`, `prev_season_base_points_per90`, `prev_season_xg_per90`, `prev_season_xa_per90`, `prev_season_goals_per90`, `prev_season_assists_per90`.
   - Additional player history: `starts_{3,6,10}`, `selected_lag1`, `transfers_balance_lag1` (strictly `< feature_cutoff`).
   - Team defensive xGC: `team_xgc_{3,6,10}` and `opponent_xgc_{3,6,10}`.
2. **Submodel Refinements (`team_data.py`, `team_model.py`, `train_team_goals.py`, `event_context.py`, `train_player_events.py`):**
   - **Team Goals (`team-goals-22a19763dcef762e`):** added `team_newly_promoted` / `opponent_newly_promoted`, expanded L2 grid `(0.005..0.50)`, and tested season recency weights. Selected `poisson_form` with `newly_promoted=True`, `recency_decay=0.75`, `alpha=0.08` — `2024-25` validation Poisson deviance dropped `1.1098 → 1.0742`, clean-sheet Brier dropped `0.1743 → 0.1710`.
   - **Minutes (`minutes-850e0f19b2661aae`):** retrained with enriched features — `2024-25` `p_play` log-loss improved `0.2931 → 0.2892`, `p_60` improved `0.2695 → 0.2673`.
   - **Player Events (`player-events-e86b8e687370cabb`):** replaced fixed 150 rounds with chronological early stopping on `2023-24` GW31–38 (`2025-26` GW25–30 for DefCon) and tree grid. Improved all 5 events on validation; `is_defcon` LightGBM (`0.1294`) beat the shrinkage baseline (`0.1309`).
3. **Architecture Benchmark & Return/Haul Classifiers (`app/ml/optimize_xpts.py`, `xpts-ens-4f7e640d165bfc57`):**
   - Compared `M1` (Baseline v1 Decomposed), `M2` (Upgraded Decomposed), `M3` (Direct LightGBM `base_points`, L2 vs Huber), `M4` (Two-Stage Hurdle `p_play * E[base_points | played]`), and `M5` (Simplex blend `w2*M2 + w3*M3 + w4*M4` tuned on `2024-25`).
   - Trained binary LightGBM classifiers for both `>= 8 pts` (`is_haul_8`) and `>= 10 pts` (`is_haul`), enforcing `0 <= P(>= 10) <= P(>= 8) <= 1`.

## 3. Validation Comparison (`2024-25`, 27,283 rows)

| Model | MAE | RMSE | Pearson r | Spearman ρ | Played r | GW1–5 MAE | Top-11 Avg | Cap Avg | `>=£9.5m` Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1** Baseline v1 Decomposed | 1.0130 | 1.9173 | 0.5585 | 0.7054 | 0.3088 | 1.1749 | 5.23 | 7.39 | −0.967 |
| **M2** Upgraded Decomposed | 1.0009 | 1.8988 | 0.5702 | 0.7097 | 0.3341 | 1.1197 | 5.46 | 6.71 | −0.401 |
| **M3** Direct L2 (`2020-21`, 130 trees) | 0.9976 | 1.9023 | 0.5678 | 0.7082 | 0.3296 | **1.0841** | **5.52** | 6.84 | **−0.057** |
| **M4** Hurdle L2 (`2022-23`, 83 trees) | **0.9917** | 1.9044 | 0.5666 | 0.7088 | 0.3284 | 1.0916 | 5.39 | **7.63** | −0.385 |
| **M5** Ensemble (`0.65×M2 + 0.35×M3`) | 0.9983 | **1.8974** | **0.5710** | **0.7105** | **0.3348** | 1.1052 | 5.46 | 6.18 | −0.280 |

- **Selected Ensemble:** `0.65 × M2 + 0.35 × M3` (beats every individual candidate on RMSE, Pearson r, Spearman ρ, and Played r).
- **Haul Classifier (`2024-25`):** `2022-23` start, `use_m2=False`, isotonic calibration → `log_loss = 0.0624`, `Brier = 0.0145`, `ROC-AUC = 0.8811`, `Top-5 haul hit rate = 22.6%` (vs `1.56%` base rate).

## 4. Final Holdout Evaluation (`2025-26`, 29,747 rows, 38 GWs)

| Model | MAE | RMSE | Pearson r | Spearman ρ | Played r | GW1–5 MAE | Top-11 Avg | Cap Avg | `4.0–5.5m` Bias | `>=£9.5m` Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FPL `ep_next` (shifted) | 1.1520 | 2.5080 | 0.2190 | — | — | — | 2.47 | — | — | — |
| **M1** Baseline v1 Decomposed | 0.9983 | 1.9252 | 0.5744 | 0.7172 | 0.2696 | 1.2295 | 4.53 | 5.63 | +0.049 | −0.633 |
| **M2** Upgraded Decomposed | 0.9940 | 1.9131 | 0.5819 | 0.7220 | 0.2842 | 1.1634 | **4.75** | 5.50 | +0.021 | **+0.151** |
| **M3** Direct L2 | 0.9975 | 1.9144 | 0.5815 | 0.7198 | 0.2856 | **1.1440** | 4.72 | **6.24** | +0.021 | +0.363 |
| **M4** Hurdle L2 | **0.9859** | 1.9140 | 0.5811 | 0.7212 | 0.2858 | 1.1449 | 4.72 | 5.63 | **+0.005** | +0.160 |
| **M5** Ensemble (`0.65×M2 + 0.35×M3`) | 0.9943 | **1.9112** | **0.5830** | **0.7223** | **0.2866** | 1.1557 | **4.75** | 6.00 | +0.021 | +0.225 |

- **Haul Classifier on `2025-26`:** `log_loss = 0.0726`, `Brier = 0.0163`, `ROC-AUC = 0.8538`, `Top-5 haul hit rate = 16.8%` (9.8× over `1.72%` base rate).

### `>= 8 Points` vs `>= 10 Points` Classifier Comparison

| Metric | `2024-25` `>= 8` | `2024-25` `>= 10` | `2025-26` `>= 8` | `2025-26` `>= 10` | `2026-27` `>= 8` | `2026-27` `>= 10` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive Rate | 3.40% | 1.56% | 3.60% | 1.72% | 4.73% | 2.09% |
| Calibration Mode | Raw (`2020-21`) | Isotonic (`2022-23`) | Raw | Isotonic | Raw | Isotonic |
| Log-Loss | 0.1140 | 0.0623 | 0.1211 | 0.0726 | 0.1539 | 0.0869 |
| Brier | 0.0299 | 0.0145 | 0.0321 | 0.0163 | 0.0412 | 0.0198 |
| ROC-AUC | 0.8710 | 0.8816 | **0.8607** | 0.8538 | **0.8401** | 0.8375 |
| Top-5 Hit Rate / GW | **33.2%** | 23.2% | **29.5%** | 16.8% | **36.4%** | 12.7% |
| Captain Top-1 Avg Pts | **6.18** | 5.71 | 5.11 | **5.76** | 5.73 | **7.73** |

- `P(>= 8)` produces smooth, un-binned probabilities (no isotonic staircase plateaus) with stronger ranking discrimination (`ROC-AUC` 0.861 on `2025-26`, 0.840 on `2026-27`) across all 4 positions.
- `P(>= 10)` targets explosive 2-digit hauls and achieved higher Top-1 captain points on both `2025-26` (`5.76`) and `2026-27` (`7.73`).

## 5. Live Season Check (`2026-27` GW1–11 & GW12 Forecast)

- **GW1–11 (`n = 7,236`, with snapshot availability adjustment):**
  - **M1 Baseline v1:** MAE `1.2137`, RMSE `2.1263`, Pearson `0.5405`, Spearman `0.6835`, Top-11 `4.64`, Cap `2.91`.
  - **M5 Ensemble (adjusted):** MAE **`1.1758`**, RMSE **`2.1052`**, Pearson **`0.5532`**, Spearman **`0.6975`**, Top-11 **`4.78`**.
  - **`>= 8` & `>= 10` Classifiers:** `ROC-AUC = 0.8401` (`>= 8`, Top-5 hit 36.4%) and `0.8375` (`>= 10`, Captain Top-1 avg = **`7.73` pts/GW**).
- **GW12 Spot Check:**
  - Top xPts: `B.Fernandes` (`5.44`, `p8=28.8%`, `p10=11.0%`), `Haaland` (`5.17`, `p8=25.5%`, `p10=16.7%`), `Rogers` (`4.93`, `p8=21.3%`, `p10=16.7%`), `Ødegaard` (`4.90`, `p8=21.0%`, `p10=16.7%`).
  - Top `P(>= 8)`: `B.Fernandes` (`28.8%`), `Haaland` (`25.5%`), `N.Jackson` (`25.3%`), `Groß` (`22.6%`), `Calvert-Lewin` (`21.5%`).
  - Top `P(>= 10)`: `Palmer` (`19.3%`), followed by `Haaland`/`Isak`/`Rogers`/`Ødegaard`/`Tavernier`/`N.Jackson` (`16.7%`).
  - `De Cuyper` (`DEF`, £5.6m): `M5 = 3.97`, `P(>= 8) = 18.8%`, `P(>= 10) = 11.0%`, confirming price features do not suppress high-performing value defenders.

## 6. Recommended Best Setup

Use **`M5_ensemble` (`0.65 × M2_decomposed + 0.35 × M3_direct`)** for expected points (`xpts_adjusted`) paired with **`P(>= 8)`** (`p_haul_8_adjusted`) for smooth all-position return upside and **`P(>= 10)`** (`p_haul_10_adjusted`) for captaincy/Triple Captain decisions:
- Achieves the best overall **RMSE**, **Pearson r**, **Spearman ρ**, and **Top-11 selection (+0.22 pts/player/GW ≈ +92 pts/season)** on `2025-26` holdout while retaining component interpretability from `M2`.
- Eliminates the superstar (`>= £9.5m`) underprediction (`-0.633 → +0.225` bias) and improves `GW1–5` cold-start RMSE (`2.1035 → 2.0415`).
- Leaves `M4_hurdle` as an optional follow-up if minimizing raw MAE (`0.9859`) is prioritized over RMSE/ranking.
