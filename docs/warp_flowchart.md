# WARP flowchart

`code/main.py` + `code/warp_functions.py` + `code/writeup_figure_functions.py`. The stages run in order and add columns to one DL player table as they go. Outputs go to `data/pass_rush_combine/`. Only the tables the writeup uses are exported. The full earlier pipeline is in `archive/pass_rush_combine_full_2026-12-21/`.

```mermaid
flowchart TD
    classDef input fill:#eef2f7,stroke:#8a9bb0,color:#1f2a37
    classDef stage fill:#ffffff,stroke:#1f2a37,color:#1f2a37
    classDef out fill:#fff4e0,stroke:#c98a1b,color:#1f2a37

    PP[(player_play<br/>games)]:::input
    GT[(game_tracking)]:::input
    CR[(combine_results<br/>players)]:::input
    CT[(combine_tracking)]:::input

    S1[1 · Rush reps and expected-pressure rates]:::stage
    S2[2 · ABS, reliability, specificity]:::stage
    S3[3 · Combine tracking inputs]:::stage
    S4[4 · WARP ladder and validation]:::stage
    S5[5 · Writeup figures]:::stage

    PP --> S1
    GT --> S1
    CR --> S2
    PP --> S2
    CT --> S3

    S1 --> S2 --> S3 --> S4 --> S5
```

## Stages

| Stage | What it does | Outputs |
|---|---|---|
| 1 | Non-nullified dropbacks with charted unblocked pressure (REG + POST) at INTERIOR_LINE or EDGE; unblocked pressures and coverage drops (a final `coverage_assignment` other than NO_ASSIGNMENT) dropped. Reads game tracking for every rush rep (each run; no cache), drops quick throws (dropback over < 2.5 s), and adjusts pressure for alignment × passing down × reaction band. Rate floors: all ≥ 50 reps, rookie and year 2+ ≥ 32. Assigns each player's WARP role from their majority rush alignment. | `rush_reps` |
| 2 | ABS: split, flying 30 and 5 tests, each residualized on weight, z-scored and equal-weighted. Reliability of pressure and ABS. ABS and NGS against every position group's efficiency outcomes (Holm-adjusted). | `reliability`, `specificity` |
| 3 | Combine tracking (raw tracking speed `s`, no extra smoothing): turn load for every drill attempt, the tracked 0 → 10 yd forty time, drill braking ÷ entry speed, shuttle plant braking and the 1 → 10 yd start. | `combine_attempts` |
| 4 | WARP = 6 tests + role start + wave + braking (edge: wave and braking counted twice). Ladder vs NGS, decomposition, descriptive link, rank movers, components. If `RUN_SCORE_VALIDATION`: nested selection over the 84-variant menu, honest class holdout, braking sensitivities. | `warp_ladder`, `warp_links`, `warp_cases`, `warp_components`, `warp_nested*`, `warp_sensitivity`, `dl_players` |
| 5 | Writeup figures: reads the exports above and reuses stage 3's Combine frames to draw the nine figures (two animated) with `writeup_figure_functions` (`wff`). | `writeup/figures/fig*`, `warp_large_sample_accuracy` |
