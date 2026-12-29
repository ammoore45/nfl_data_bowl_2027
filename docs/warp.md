# WARP: Weight-Adjusted Rush Potential

`code/main.py` + `code/warp_functions.py` (imported as `wf`). Outputs go to `data/pass_rush_combine/`. Flowchart: [warp_flowchart.md](warp_flowchart.md).

**Scope.** The pipeline computes and exports only what the writeup uses. The earlier full pipeline also ran gate S1, the NGS baselines, team checks, the R1–R3 regressions, the sprint, weighting, inclusion and tuning checks, sensors vs stopwatch, the game-tracking mechanism (gates M0–M4), and the tier and draft-value tables. It is kept in `archive/pass_rush_combine_full_2026-12-21/` (gitignored). Gates S1 and M0–M4 were declared before they ran, in the experiment log (archived with that pipeline, outside the repository).

## Question

Which Combine measurements are tied to NFL pass-rush success, and does the Combine's own tracking add to the stopwatch?

## How to run

```
conda activate data_bowl_2027
cd code
python main.py
```

`main.py` takes about 35 seconds with `RUN_SCORE_VALIDATION=True`, figures included. Every run reads the three game-tracking season files directly (about 10 s, only the columns it needs) and keeps the current rush reps. There is no cache to go stale, and the pipeline reads nothing from `archive/` or `data/archive/`: it needs only the Kaggle files in `data/`.

## Configuration (.env)

Every setting is read from `.env` in the repository root at the point of use (`main.py` loads it with `load_dotenv`). The README holds a copy-ready example file. The values below reproduce the writeup. Change one and re-run `main.py`: there is no cache, so every stage picks up the new value.

### Paths

| Variable | Writeup value | What it tunes |
|---|---|---|
| `OUTPUT_DIR` | data/pass_rush_combine | Folder (relative to the repository root) that the result tables are written to. |
| `WRITEUP_FIGURE_DIR` | writeup/figures | Folder that stage 5 saves the writeup figures to. |

### Game tracking and rep selection

| Variable | Writeup value | What it tunes |
|---|---|---|
| `SEASON_TYPES` | REG,POST | Season types (comma-separated) kept for every game outcome: rush reps and the 12 specificity outcomes. `REG` alone drops playoff games. |
| `TRACKING_SEASONS` | 2023,2024,2025 | Game-tracking season files read for the rush frames. Dropping a season shortens the run but loses reps and players. |
| `PASS_DOWN_YTG` | 5 | 3rd/4th down with at least this many yards to go counts as a passing down, one axis of the expected-pressure cell. |
| `MIN_DROPBACK_SECONDS` | 2.5 | Drops rush reps whose dropback ends sooner (quick throws that give no time to pressure) and re-centers the adjustment. Reps without tracking are kept. `0` turns the filter off. |
| `MIN_REPS` | 50 | Rush reps a player needs for an all-seasons pressure rate. Higher means steadier rates but fewer players. |
| `MIN_WINDOW_REPS` | 32 | Rush reps a player needs for a rookie-only or year 2+ rate. |
| `MAIN_WINDOW` | All | Outcome window for the headline results: `All` (every tracked season) or `Rookie`. Also sets which rep floor the reliability check uses. |
| `FOCUS_ROLE` | ALL | `ALL` keeps every rush rep. `INTERIOR_LINE` or `EDGE` keeps only that alignment's reps from players who line up there on most of their rush reps. |
| `REACTION_ADJUST` | True | `True` adds the reaction-time band to the expected-pressure cell (alignment × passing down × reaction band). Any other value leaves the cell at alignment × passing down. |

### Combine tests and drill tracking

| Variable | Writeup value | What it tunes |
|---|---|---|
| `MIN_N` | 12 | Smallest sample for a correlation or for a score component. Below it a correlation returns NaN and a component is left out. |
| `MIN_TESTS` | 3 | Official tests a player needs for an ABS score. Lower keeps more players on noisier scores. |
| `ONSET_SPEED` | 0.5 | Speed (yd/s) at which a Combine attempt's tracked clock starts. Sets the tracked start times. |
| `MOVE_SPEED` | 0.5 | Speed (yd/s) that marks a rusher's first movement after the snap in game tracking. Sets each rep's reaction time and band. |
| `PLANT_SPEED` | 1.5 | A drill plant is a local speed minimum under this speed (yd/s). Sets where braking and turn load are measured. |
| `BRAKE_WINDOW` | 6 | Frames before each plant searched for the peak deceleration (6 frames = 0.6 s at 10 Hz). |

### Inference and resampling

| Variable | Writeup value | What it tunes |
|---|---|---|
| `SEED` | 7 | Random seed for every bootstrap and cross-validation split. |
| `BOOTSTRAPS` | 2000 | Bootstrap draws for the WARP gains and their intervals. Fewer is faster but gives rougher intervals. |
| `LADDER_REPEATS` | 50 | Repeats of 5-fold cross-validation for the WARP ladder and the sensitivities. |
| `NESTED_REPEATS` | 20 | Outer repeats of 5-fold cross-validation for the nested WARP validation. |
| `RUN_SCORE_VALIDATION` | True | `True` runs the nested validation, the honest class holdout and the braking sensitivities. Anything else skips them, so `warp_nested`, `warp_nested_picks` and `warp_sensitivity` are not refreshed. |

### Writeup

| Variable | Writeup value | What it tunes |
|---|---|---|
| `EXAMPLE_PLAYER` | Gervon Dexter | The player the writeup figures follow (highlighted in orange). Must match a `display_name` in `players.csv`. |
| `TURN_LOAD_COMPARISON_PLAYER` | Elijah Roberts | The second player in the turn-load figure. Hand-picked: an interior lineman with low turn load whose drill path has nearly the same shape as the example player's. Must match a `display_name` in `players.csv`. |

`EDGE_CACHE`, `MIN_FEATURE_N`, `REP_GRID`, `SPEED_PEAK_CAP`, `PERMUTATIONS`, `HOLDOUT_PERMUTATIONS` and `TUNING_REPEATS` were used only by the archived stages and have been removed from `.env`. `WAVE_DRILL` was removed on 2026-12-25: the wave drill's `drill_name` (FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION) is now hard-coded in `get_braking_drills`, and `get_wave_drill` reads it from there.

## Exports

| Table | Used for |
|---|---|
| `rush_reps` | Expected-pressure matrix (Figure 3) |
| `reliability` | Pressure-rate and ABS reliability, minimum detectable ρ (Limitations) |
| `specificity` | ABS and NGS against 12 outcomes at five positions, Holm-adjusted (Figure 1, ABS section) |
| `combine_attempts` | Per-attempt turn load (Figure 6) |
| `warp_ladder` | Score ladder and decomposition (Figure 7, Evaluation) |
| `warp_links` | WARP and NGS rank ρ (Figure 8) |
| `warp_cases` | Ranks and rank movers (Figures 2, 4, 8, 9) |
| `warp_components` | Each player's WARP components as z-scores (Figure 6) |
| `warp_nested`, `warp_nested_picks` | Honest class holdout (Limitations) |
| `warp_sensitivity` | Braking-definition sensitivity (Limitations) |
| `dl_players` | Every DL with tests, rates, inputs and scores (all figures) |

## Writeup figures

**Name.** The score is **WARP, Weight-Adjusted Rush Potential**, in the writeup, the code and the output files (`warp_*.csv`). Files in the archive folders use the score's earlier name.

Stage 5 of `main.py` draws the writeup's nine figures (two animated) with `code/writeup_figure_functions.py` (imported as `wff`), after the tables are exported. It reads `dl_players`, `warp_cases`, `warp_components` (each player's WARP components as z-scores), `rush_reps` (the adjusted rush reps), `warp_ladder`, `warp_links` and `combine_attempts`, plus the Combine tracking frames already loaded in stage 3.
- **Figures.**
  1. Motivation: the NGS athleticism score against 12 per-play outcomes at five positions
  2. Hook: Dexter against the drafted DL of his own class (2023), with his rank by draft, NGS, WARP and pressure
  3. Expected-pressure matrix, expected → actual in each cell
  4. Turn load (GIF and still)
  5. Braking (GIF of Dexter's wave shuffle, and still)
  6. Dexter's profile
  7. Score ladder (R² bars with rank ρ beside each)
  8. NGS vs WARP regressions, side by side
  9. Leave-one-out fit
- **Limits.** The writeup keeps to ≤ 2,000 words and ≤ 9 tables + figures. The draft split and the game-movement map are cut from it, and their code is archived.
- **Primary metrics.** Out-of-sample R² and rank ρ (partial Spearman, weight + class), both reported throughout.
- **Large-sample accuracy.** The fit figure also exports `warp_large_sample_accuracy.csv`: WARP and NGS on rushers with > 200 rushes, using full-sample leave-one-out predictions.
- **Figure text.** The title names the figure in title case, the subtitle says what is shown, and the bottom note holds only caveats and method details. Findings go in the writeup captions.
- Colors carry one meaning throughout: orange is the example player, blue is WARP or the finding, gray is context. Fonts are Barlow (`writeup/fonts`, OFL).
- The expected-pressure matrix shows the full cell (alignment × passing down × reaction band) and sums each rep's expectation over the example player's own reps. Each cell reads expected → actual pressures and is colored by actual minus expected. The calculation (rushes × average pressure rate = expected) is worked through once in the note under the grid, on the top-left cell. Cells with fewer than 20 of his rushes are printed small and gray.
- The fit figure plots leave-one-out misses (points on draft class + weight + WARP) against a 95% binomial range at the sample's average pressure rate.

## Method

- **Rush reps (stage 1).** A rush rep is a non-nullified dropback (pass result C, I, IN, S or R) on which a Combine DL has a charted `unblocked_pressure` value and is listed at INTERIOR_LINE or EDGE. Reps at other listings (OLB, MLB, CB, SLOT_CB) are dropped.
  - Coverage drops are not rushes: reps with a final `coverage_assignment` other than NO_ASSIGNMENT are dropped, because `unblocked_pressure` is charted on some of them too. Reps that show coverage only at the snap (`coverage_assignment_at_snap`) and end NO_ASSIGNMENT stay.
  - Pressure means `time_to_pressure` is present. Pressures charted as unblocked are dropped.
  - Quick throws are dropped: reps whose dropback ends before 2.5 s in game tracking (`MIN_DROPBACK_SECONDS`).
  - Flags have their cell mean subtracted. The cell is alignment × passing down × reaction band (first frame with tracking speed `s` ≥ 0.5 yd/s after the snap: ≤ 0.2, 0.3, 0.4, 0.5, 0.6+ s, untracked).
  - Season and draft class are not in the cell, because they lowered held-out-player prediction. The statistics still control draft class. The player values don't, so compare players within class.
  - Rates cover all seasons (≥ 50 reps), the rookie year and year 2+ (≥ 32 reps). All DL are kept (`FOCUS_ROLE=ALL`).
  - Each rusher's WARP role is his majority alignment over all rush reps: edge if at least half are EDGE, otherwise interior.
- **Athleticism beyond size (stage 2).**
  - Seven components: the 10-yd split and the flying 30 (forty − split), so the sprint's start isn't counted twice; the 3-cone and shuttle (timed components are sign-flipped); vertical, broad and bench.
  - Each is residualized on Combine weight (pooled over draft years), z-scored and averaged with equal weight (≥ 3 components).
  - No weights are fitted to the outcome.
- **Statistic.** Partial Spearman: ranks residualized on weight + draft-year dummies (plus listed controls).
  - p-values come from a t test on n − 2 − k degrees of freedom; 95% CIs use Fisher z.
  - `reliability.csv` holds the pressure-rate split-half (odd vs even games, Spearman–Brown), ABS's standardized alpha, the disattenuated link and the minimum detectable ρ.
- **Specificity (stage 2).** ABS is built within each group and tested against that group's efficiency outcomes, as is the NGS athleticism score. Holm-adjusted p-values within each score's 12 outcomes. Each outcome is cell-adjusted, and fewer is better for pressure allowed:
  - WR/TE: yards per route, target rate, separation.
  - OL: pressure allowed.
  - DL: pressure, sacks, run tackles.
  - DB: run tackles, tackles in coverage.
- **Combine tracking inputs (stage 3).**
  - Speed is the tracking `s` as delivered, which the provider already smooths; the pipeline adds no smoothing (until 2026-12-24 it applied a 3-frame rolling mean). The one exception is shuttle braking, whose speed comes from position differences and gets a centered 3-frame mean.
  - Turn load for every drill attempt: the 95th percentile of speed × turn rate over frames faster than 2 yd/s inside the move window. A player's value is his median attempt; WARP uses the wave drill's.
  - The tracked 0 → 10 yd forty time from the 0.5 yd/s onset (`trackTen`, a start option in the validation menu).
- **Weight-Adjusted Rush Potential, WARP (stage 4, exploratory).** Chosen from about 130 candidates on these players. An equal-weight mean of weight-residualized z-scores:
  - the six ABS tests besides the 10-yd split;
  - the start: the official 10-yd split for edge rushers; for interior rushers the onset-free tracked forty time from 1 to 10 yards (official split if untracked);
  - wave turn load;
  - normalized braking: the mean of four z-scores, re-standardized. Three are drill braking ratios (wave shuffle legs before the release peak, four-bag legs except the last, body-control legs between plants or ≥ 90°/s turn peaks). Each is the peak deceleration in the 0.6 s before a plant (a local speed minimum < 1.5 yd/s, minima within 3 frames merged) divided by the entry speed (peak speed in that window, floor 0.5 yd/s): median over legs, then over attempts. The fourth is raw shuttle braking, the mean peak deceleration into the shuttle's first two plants;
  - for edge rushers, wave turn load and braking a second time.
  - A score needs ≥ 3 official tests; missing components are skipped in the mean.
- **WARP evaluation.**
  - Points = 100 × adjusted pressure. Every model is OLS of points on draft-class effects + Combine weight + one score.
  - Repeated 5-fold CV stratified by class (50 repeats). R² = 1 − SSE / SSE of the training class mean. Paired player bootstrap of the R² gain (2,000 draws), and the gain with the 3 players it helps most removed. Held-out class R² fits on two classes and scores the third within class.
  - Ladder: ABS → ABS-W (+ wave) → + braking → WARP, each against NGS on the same players. Decomposition: WARP with each piece removed.
  - Validation (`RUN_SCORE_VALIDATION`): nested selection, where each training fold picks the variant with the lowest leave-one-out error (hat-matrix shortcut), from an 84-variant menu (braking none / raw / normalized / hardest × start official / interior 1 → 10 / all 1 → 10 / tracked 10 × wave none / once / edge double × edge braking once / twice). The honest class holdout makes the selection on two classes and scores the third within class. The archived pipeline also ran a 3,780-variant wide menu.
  - Sensitivities: plant speed 1.0 / 2.0 yd/s, braking window 0.4 / 0.8 s, raw braking, and atypical wave clips (fewer than 2 shuffle legs, or under 5 s of movement) set missing.
  - Rank movers: WARP rank vs NGS rank, and whether players who move ≥ 15 ranks move toward their pressure rank.
  - Descriptive link (`warp_links.csv`): WARP and NGS partial ρ on the WARP sample. It reuses the outcome WARP was built on.

## Figures

The pipeline draws only the writeup's nine figures, in stage 5 (see Writeup figures). The archived pipeline's figures (`fig_*.png`, `warp_*.png` in `data/pass_rush_combine/figures/`) are no longer regenerated.
