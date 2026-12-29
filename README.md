# WARP

Code for my NFL Big Data Bowl 2027 entry ("Combine to NFL Performance").

Kaggle competition: [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027)

## Project: WARP

Which Combine measurements are tied to NFL pass-rush success, and what does the Combine's own tracking add to the stopwatch?

- **Athleticism Beyond Size (ABS).** Each of the seven official tests is adjusted for body weight, standardized and averaged with equal weight. Nothing is fitted to NFL outcomes. Across 12 rookie-contract outcomes at five positions, ABS has a reliable link only to DL pressure.
- **WARP, Weight-Adjusted Rush Potential.** ABS plus three Combine tracking metrics: an onset-free start for interior rushers, wave-drill turn load and normalized braking. Out of sample it explains about 40% of the player-to-player differences in expected-adjusted pressure rate, against about 9% for NFL Next Gen Stats' athleticism score, the baseline.


The pipeline exports only the tables the writeup uses. The earlier full pipeline (size gate S1, draft value, game-tracking mechanism, sensors vs stopwatch) is in `archive/` (gitignored).

Method and configuration: [docs/warp.md](docs/warp.md). Draft writeup: [writeup/pass_rush_combine_writeup.md](writeup/pass_rush_combine_writeup.md).

## Repository layout

```
nfl_data_bowl_2027/
├── code/
│   ├── main.py                          # Runs the WARP pipeline
│   ├── writeup_figure_functions.py      # Figure functions and the shared figure style
│   └── warp_functions.py                # Every pipeline function (imported as wf)
├── docs/
│   ├── warp.md                          # Method and configuration
│   └── warp_flowchart.md                # Mermaid flowchart of the pipeline
├── writeup/
│   ├── pass_rush_combine_writeup.md     # Working draft of the competition writeup
│   ├── figures/                         # Writeup figures
│   ├── fonts/                           # Barlow, used in the figures (OFL)
├── data/                                # Kaggle files + pipeline outputs (gitignored)
├── logs/                                # Pipeline logs (gitignored)
├── environment.yaml                     # Conda environment
└── .env                                 # Config values (never committed)
```

## Data

Download the competition files from Kaggle into `data/`:
- `players.csv`, `combine_results.csv`, `combine_tracking.csv`
- `player_career_successes.csv`, `player_play.csv`, `games.csv`
- `game_tracking_2023.csv`, `game_tracking_2024.csv`, `game_tracking_2025.csv`

## Environment

```
conda env create -f environment.yaml
conda activate data_bowl_2027
```

## Configuration (.env)

The pipeline reads its settings from a `.env` file in the repository root, which is never committed. Create it with the contents below. These values reproduce the writeup. What each variable means and what changing it affects is in [docs/warp.md](docs/warp.md#configuration-env).

```
# Paths
OUTPUT_DIR=data/pass_rush_combine
WRITEUP_FIGURE_DIR=writeup/figures

# Game tracking and rep selection
SEASON_TYPES=REG,POST
TRACKING_SEASONS=2023,2024,2025
PASS_DOWN_YTG=5
MIN_DROPBACK_SECONDS=2.5
MIN_REPS=50
MIN_WINDOW_REPS=32
MAIN_WINDOW=All
FOCUS_ROLE=ALL
REACTION_ADJUST=True

# Combine tests and drill tracking
MIN_N=12
MIN_TESTS=3
ONSET_SPEED=0.5
MOVE_SPEED=0.5
PLANT_SPEED=1.5
BRAKE_WINDOW=6

# Inference and resampling
SEED=7
BOOTSTRAPS=2000
LADDER_REPEATS=50
NESTED_REPEATS=20
RUN_SCORE_VALIDATION=True

# Writeup
EXAMPLE_PLAYER=Gervon Dexter
TURN_LOAD_COMPARISON_PLAYER=Elijah Roberts
```

## Running the pipeline

1. Create `.env` as shown in [Configuration](#configuration-env).
2. Run:

```
conda activate data_bowl_2027
cd code
python main.py
```

Each run reads game tracking for every DL pass-rush rep straight from the season files (no cache) and takes about 35 seconds, figures included. The pipeline needs only the Kaggle files in `data/`, nothing from `archive/`. Result tables go to `data/pass_rush_combine/`, and logs to `logs/`. The last stage draws the writeup figures into `writeup/figures/`.
