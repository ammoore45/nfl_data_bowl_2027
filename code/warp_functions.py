"""Functions for the WARP (Weight-Adjusted Rush Potential) pipeline.

Combine athleticism beyond size → NFL pass-rush pressure.

Stages (run from code/main.py):
    1. Players, pass-rush reps and expected-pressure rates (game tracking
       supplies the reaction band and the dropback end).
    2. Athleticism Beyond Size (ABS), its reliability, and specificity
       across every position group.
    3. Combine tracking inputs: the onset-free start, turn load and braking.
    4. Weight-Adjusted Rush Potential (WARP): the
       score ladder vs NGS, rank movers, honest nested validation and the
       braking sensitivity.

Only the tables the writeup and its figures use are exported; main.py
draws the writeup figures from them with writeup_figure_functions.py.
"""

import datetime as dt
import itertools
import logging
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

pd.options.mode.chained_assignment = None


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def get_root_dir() -> Path:
    """Return the repository root (the folder above code/).

    Args:
        None

    Returns:
        Path: Absolute path to the repository root.
    """
    return Path(__file__).resolve().parent.parent


def create_logger() -> None:
    """Send log messages to a timestamped file in logs/ and to the console.

    Args:
        None

    Returns:
        None
    """
    log_dir = get_root_dir() / "logs"
    log_dir.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    log_path = log_dir / f"warp_{stamp}.log"
    handlers = [logging.FileHandler(log_path), logging.StreamHandler()]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
    )


def get_output_dir() -> Path:
    """Return the output folder, creating it if needed.

    Args:
        None

    Returns:
        Path: Absolute path to OUTPUT_DIR.
    """
    out_dir = get_root_dir() / os.getenv("OUTPUT_DIR")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def export_table(table: pd.DataFrame, name: str) -> None:
    """Write a results table to the output folder as CSV.

    Args:
        table (pd.DataFrame): Table to export.
        name (str): File stem.

    Returns:
        None
    """
    path = get_output_dir() / f"{name}.csv"
    table.to_csv(path, index=False)
    logging.info(f"Exported {name} ({len(table)} rows) to {path}")


def export_logged_table(
    table: pd.DataFrame, name: str, title: str, digits: int = 3
) -> None:
    """Write a results table to CSV and log it, rounded, under a title.

    Args:
        table (pd.DataFrame): Table to export.
        name (str): File stem.
        title (str): Heading for the log message.
        digits (int): Decimal places shown in the log.

    Returns:
        None
    """
    export_table(table, name)
    rounded = table.round(digits)
    logging.info(f"{title}:\n{rounded.to_string(index=False)}")


def get_sheet_components() -> dict:
    """The seven athleticism components and their signs.

    The sprint enters as the 10-yard split and the flying 30 (forty − split),
    so the start and top speed don't overlap. The other five are the official
    3-cone, shuttle, vertical, broad jump and bench.

    Args:
        None

    Returns:
        dict: Player-table column -> sign (+1 = higher is more athletic).
    """
    return {
        "ten_yd_split": -1,
        "flyingThirty": -1,
        "three_cone": -1,
        "short_shuttle": -1,
        "vertical": 1,
        "broad_jump": 1,
        "bench_reps": 1,
    }


# ---------------------------------------------------------------------------
# Players and pass-rush outcomes
# ---------------------------------------------------------------------------


def get_dl_players() -> pd.DataFrame:
    """Load the Combine DL group with official results, NGS scores and pick.

    Args:
        None

    Returns:
        pd.DataFrame: One row per Combine DL with combine_results columns,
            name, NFL position, pick, logPick and flyingThirty.
    """
    data_dir = get_root_dir() / "data"
    results = pd.read_csv(data_dir / "combine_results.csv")
    players = pd.read_csv(data_dir / "players.csv")
    player_cols = [
        "nfl_id", "display_name", "nfl_position", "draft_overall_pick"
    ]
    players = players[player_cols]
    dl = results[results["combine_position"] == "DL"]
    dl = dl.merge(players, on="nfl_id", how="left")
    # Undrafted players are placed just past the last pick so draft slot
    # stays a continuous control.
    picks = dl["draft_overall_pick"].fillna(300)
    dl["logPick"] = np.log(picks)
    # The flying 30 is the 10-to-40 segment of the same forty run (s).
    dl["flyingThirty"] = dl["forty"] - dl["ten_yd_split"]
    dl.reset_index(drop=True, inplace=True)
    logging.info(f"Combine DL players: {len(dl)}")
    return dl


def create_pressure_adjustment(reps: pd.DataFrame, cell: list) -> pd.Series:
    """Each rep's pressure minus the mean pressure of its context cell.

    Args:
        reps (pd.DataFrame): Rush reps with pressure and the cell columns.
        cell (list): Columns that define the context cell.

    Returns:
        pd.Series: Adjusted pressure aligned to reps' index.
    """
    cell_mean = reps.groupby(cell)["pressure"].transform("mean")
    return reps["pressure"] - cell_mean


def get_rush_reps(player_ids: pd.Series) -> pd.DataFrame:
    """Build adjusted pass-rush reps for the given players.

    A rush rep is a non-nullified dropback (pass result C, I, IN, S or R) on
    which the player has a charted unblocked_pressure value and is listed at
    INTERIOR_LINE or EDGE. Reps at any other listing (OLB, MLB, SLOT_CB, CB)
    are dropped. Reps with a final coverage_assignment other than
    NO_ASSIGNMENT are dropped: the player dropped into coverage. Reps that
    show coverage only at the snap stay. Pressure is any charted
    time_to_pressure. Reps with an unblocked pressure are dropped, so a
    pressure only counts when the rusher beat a blocker. Each rep has its
    alignment × passing-down cell mean subtracted. Season and draft class are
    not in the cell: they don't improve the expected rate for held-out
    players, and the statistics control draft class.

    Args:
        player_ids (pd.Series): nfl_id values to keep.

    Returns:
        pd.DataFrame: One row per rush rep with raw and adjusted pressure,
            charted get-off and season number.
    """
    # Declare the games to use and what yards-to-go counts as a passing down.
    season_types = os.getenv("SEASON_TYPES").split(",")
    pass_down_ytg = float(os.getenv("PASS_DOWN_YTG"))
    data_dir = get_root_dir() / "data"

    # Load the games and keep the configured season types.
    games = pd.read_csv(data_dir / "games.csv")
    games = games[games["season_type"].isin(season_types)]
    games = games[["game_id", "season"]]

    # Load the player-play rows and keep the pass rushes.
    cols = [
        "game_id", "play_id", "nfl_id", "team_abbr", "possession_team",
        "lined_up_position", "pass_result", "play_nullified_by_penalty",
        "unblocked_pressure", "time_to_pressure", "down", "yards_to_go",
        "player_get_off", "coverage_assignment",
    ]
    plays = pd.read_csv(data_dir / "player_play.csv", usecols=cols)
    # Unblocked pressure is charted on some coverage drops too, so the final
    # coverage assignment separates them from rushes.
    is_coverage = (
        plays["coverage_assignment"].notna()
        & (plays["coverage_assignment"] != "NO_ASSIGNMENT")
    )
    is_rush = (
        (plays["team_abbr"] != plays["possession_team"])
        & plays["pass_result"].isin(["C", "I", "IN", "S", "R"])
        & (plays["play_nullified_by_penalty"] != "Y")
        & plays["unblocked_pressure"].notna()
        & plays["unblocked_pressure"].ne(True)
        & plays["lined_up_position"].isin(["INTERIOR_LINE", "EDGE"])
        & plays["nfl_id"].isin(player_ids)
        & ~is_coverage
    )

    # Load each player's draft class.
    years = pd.read_csv(data_dir / "combine_results.csv")
    years = years[["nfl_id", "draft_year"]]

    # Merge everything together and add the context and split columns.
    reps = plays[is_rush].merge(games, on="game_id", how="inner")
    reps = reps.merge(years, on="nfl_id", how="left")
    reps["pressure"] = np.where(reps["time_to_pressure"].notna(), 1, 0)
    is_pass_down = (
        (reps["down"] >= 3) & (reps["yards_to_go"] >= pass_down_ytg)
    )
    reps["passDown"] = np.where(is_pass_down, "pass", "other")
    reps["alignment"] = reps["lined_up_position"]
    cell = ["alignment", "passDown"]
    reps["pressureAdj"] = create_pressure_adjustment(reps, cell)
    reps["seasonNumber"] = reps["season"] - reps["draft_year"] + 1
    game_rank = reps["game_id"].rank(method="dense").astype(int)
    reps["half"] = game_rank % 2

    player_count = reps["nfl_id"].nunique()
    pressure_rate = reps["pressure"].mean()
    logging.info(
        f"Rush reps: {len(reps)} from {player_count} players; "
        f"pressure rate {pressure_rate:.3f}"
    )
    return reps


def find_reaction_times(
    frames: pd.DataFrame, reps: pd.DataFrame
) -> pd.DataFrame:
    """Reaction time per rush rep: seconds from the snap to MOVE_SPEED.

    The reaction time is the first frame at or above MOVE_SPEED after the
    snap.

    Args:
        frames (pd.DataFrame): Output of get_rush_frames.
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        pd.DataFrame: game_id, play_id, nfl_id and reactionTime (reps with
            tracking only).
    """
    move_speed = float(os.getenv("MOVE_SPEED"))
    key_cols = ["game_id", "play_id", "nfl_id"]
    is_moving = (frames["ts"] >= 0) & (frames["s"] >= move_speed)
    moving = frames[is_moving]
    reaction = moving.groupby(key_cols)["ts"].min()
    reaction = reaction.rename("reactionTime").reset_index()
    logging.info(f"Reaction times: {len(reaction)} of {len(reps)} rush reps")
    return reaction


def create_reaction_adjustment(
    reps: pd.DataFrame, reaction: pd.DataFrame
) -> pd.DataFrame:
    """Add a reaction band to the context cell and recompute pressureAdj.

    Bands: ≤ 0.2, 0.3, 0.4, 0.5, ≥ 0.6 s, and "untracked" for reps without
    tracking.

    Args:
        reps (pd.DataFrame): Output of get_rush_reps (every DL rep, before
            any focus filter).
        reaction (pd.DataFrame): Output of find_reaction_times.

    Returns:
        pd.DataFrame: Reps with reactionTime, reactionBand and the recomputed
            pressureAdj.
    """
    # Skip the adjustment unless REACTION_ADJUST is on.
    if os.getenv("REACTION_ADJUST") != "True":
        return reps

    # Attach each rep's reaction time and bin it into a band.
    key_cols = ["game_id", "play_id", "nfl_id"]
    reps = reps.merge(reaction, on=key_cols, how="left")
    rounded = reps["reactionTime"].round(1)
    conditions = [
        rounded.isna(),
        rounded <= 0.2,
        rounded == 0.3,
        rounded == 0.4,
        rounded == 0.5,
    ]
    choices = ["untracked", "0.2", "0.3", "0.4", "0.5"]
    reps["reactionBand"] = np.select(conditions, choices, default="0.6+")

    # Re-center pressure within alignment × down × reaction-band cells.
    cell = ["alignment", "passDown", "reactionBand"]
    reps["pressureAdj"] = create_pressure_adjustment(reps, cell)
    band_counts = reps["reactionBand"].value_counts().to_dict()
    logging.info(f"Reaction bands: {band_counts}")
    return reps


def find_dropback_ends(
    frames: pd.DataFrame, reps: pd.DataFrame
) -> pd.DataFrame:
    """End of each rush rep's dropback in seconds after the snap.

    The dropback ends at the throw, sack, run or interrupted pass.

    Args:
        frames (pd.DataFrame): Output of get_rush_frames.
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        pd.DataFrame: game_id, play_id, nfl_id and dropbackEnd (NaN when no
            end event is tracked).
    """
    key_cols = ["game_id", "play_id", "nfl_id"]
    ends = frames.groupby(key_cols)["tend"].first()
    ends = ends.rename("dropbackEnd").reset_index()
    tracked = ends["dropbackEnd"].notna().sum()
    logging.info(f"Dropback ends: {tracked} of {len(reps)} rush reps")
    return ends


def create_dropback_filter(
    reps: pd.DataFrame, ends: pd.DataFrame
) -> pd.DataFrame:
    """Drop reps whose dropback ended before MIN_DROPBACK_SECONDS.

    pressureAdj is re-centered on the kept reps. Reps without a tracked
    dropback end are kept. A threshold of 0 returns the reps unchanged.

    Args:
        reps (pd.DataFrame): Rush reps for every DL (after the reaction
            adjustment, before any focus filter).
        ends (pd.DataFrame): Output of find_dropback_ends.

    Returns:
        pd.DataFrame: Kept reps with dropbackEnd and the re-centered
            pressureAdj.
    """
    minimum = float(os.getenv("MIN_DROPBACK_SECONDS"))
    if minimum <= 0:
        return reps
    key_cols = ["game_id", "play_id", "nfl_id"]
    reps = reps.merge(ends, on=key_cols, how="left")
    is_kept = (reps["dropbackEnd"] >= minimum) | reps["dropbackEnd"].isna()
    kept = reps[is_kept].copy()
    cell = ["alignment", "passDown"]
    if "reactionBand" in kept.columns:
        cell.append("reactionBand")
    kept["pressureAdj"] = create_pressure_adjustment(kept, cell)
    logging.info(
        f"Dropback filter ≥ {minimum} s: kept {len(kept)} of {len(reps)} "
        "rush reps"
    )
    return kept


def get_focus_reps(reps: pd.DataFrame) -> pd.DataFrame:
    """Keep the focus role's reps from players who mostly rush in that role.

    FOCUS_ROLE names the alignment (INTERIOR_LINE or EDGE); ALL keeps every
    rep.

    Args:
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        pd.DataFrame: The focus reps.
    """
    role = os.getenv("FOCUS_ROLE")
    if role == "ALL":
        return reps
    alignments = reps.groupby("nfl_id")["alignment"]
    share = alignments.agg(lambda a: (a == role).mean())
    players = share[share > 0.5].index
    is_focus = (reps["alignment"] == role) & reps["nfl_id"].isin(players)
    focus = reps[is_focus].copy()
    logging.info(
        f"Focus role {role}: {len(players)} players, "
        f"{len(focus)} of {len(reps)} rush reps"
    )
    return focus


def get_main_outcome() -> dict:
    """Column names of the main pressure outcome, chosen by MAIN_WINDOW.

    All = every tracked season, Rookie = rookie season only.

    Args:
        None

    Returns:
        dict: pressure (adjusted rate), raw (raw rate) and reps (rep count)
            column names.
    """
    window = os.getenv("MAIN_WINDOW")
    return {
        "pressure": f"pressure{window}",
        "raw": f"rawPressure{window}",
        "reps": f"reps{window}",
    }


def create_pressure_rates(reps: pd.DataFrame) -> pd.DataFrame:
    """Adjusted pressure rates per player for all seasons, rookie and year 2+.

    Args:
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        pd.DataFrame: One row per player with rate and rep-count columns per
            window (NaN below the minimum reps).
    """

    # Get the floors for all and by category and split data
    min_reps = int(os.getenv("MIN_REPS"))
    min_window_reps = int(os.getenv("MIN_WINDOW_REPS"))
    rookie = reps[reps["seasonNumber"] == 1]
    later = reps[reps["seasonNumber"] >= 2]
    windows = {
        "All": (reps, min_reps),
        "Rookie": (rookie, min_window_reps),
        "Later": (later, min_window_reps),
    }
    rates = []

    # Iterate through checks and create the pressure rate tables
    for label, (part, minimum) in windows.items():
        agg = part.groupby("nfl_id").agg(
            reps=("pressure", "size"),
            pressure=("pressureAdj", "mean"),
            rawPressure=("pressure", "mean"),
        )
        agg.loc[agg["reps"] < minimum, ["pressure", "rawPressure"]] = np.nan
        agg.columns = [f"{col}{label}" for col in agg.columns]
        rates.append(agg)
    
    # Concat tables column-wise and reset index to get nfl_id as a column
    table = pd.concat(rates, axis=1)
    table.reset_index(inplace=True)
    counts = {key: table[f"pressure{key}"].notna().sum() for key in windows}
    logging.info(
        f"Players with pressure rates: all {counts['All']}, "
        f"rookie {counts['Rookie']}, year 2+ {counts['Later']}"
    )
    return table


def create_rush_role_table(reps: pd.DataFrame) -> pd.DataFrame:
    """Each rusher's majority alignment over all of his pass-rush reps.

    Args:
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        pd.DataFrame: nfl_id, edgeShare and rushRole (EDGE or
            INTERIOR_LINE).
    """
    alignments = reps.groupby("nfl_id")["alignment"]
    share = alignments.agg(lambda a: (a == "EDGE").mean())
    share = share.rename("edgeShare").reset_index()
    is_interior = share["edgeShare"] < 0.5
    share["rushRole"] = np.where(is_interior, "INTERIOR_LINE", "EDGE")
    return share


# ---------------------------------------------------------------------------
# Game tracking: rush frames for the reaction band and the dropback end
# ---------------------------------------------------------------------------


def get_season_tracking(keys: pd.DataFrame) -> pd.DataFrame:
    """Read the season tracking files in chunks, keeping the given reps.

    Each file is scanned once per run (about 10 s for all three seasons), so
    the frames always match the current rep definition.

    Args:
        keys (pd.DataFrame): game_id, play_id and nfl_id of the reps.

    Returns:
        pd.DataFrame: Tracking frames for the reps.
    """
    key_cols = ["game_id", "play_id", "nfl_id"]
    cols = key_cols + ["time", "event", "x", "s"]
    parts = []
    for season in os.getenv("TRACKING_SEASONS").split(","):
        path = get_root_dir() / f"data/game_tracking_{season}.csv"
        chunks = pd.read_csv(path, usecols=cols, chunksize=3_000_000)
        for chunk in chunks:
            part = chunk.merge(keys, on=key_cols, how="inner")
            parts.append(part)
        logging.info(f"Read game tracking for season {season}")
    return pd.concat(parts, ignore_index=True)


def find_play_events(tracking: pd.DataFrame, events: list) -> pd.DataFrame:
    """First time of each listed event on each rep.

    Args:
        tracking (pd.DataFrame): Tracking frames with a parsed time column t.
        events (list): Event names to time.

    Returns:
        pd.DataFrame: game_id, play_id, nfl_id and one time column per event
            seen in the data.
    """
    key_cols = ["game_id", "play_id", "nfl_id"]
    is_event = tracking["event"].isin(events)
    times = tracking[is_event].groupby(key_cols + ["event"])["t"].min()
    return times.unstack().reset_index()


def find_rolling_mean(values: pd.Series, window: int = 3) -> pd.Series:
    """Centered rolling mean that keeps the end frames.

    Args:
        values (pd.Series): Values in frame order.
        window (int): Frames in the rolling window.

    Returns:
        pd.Series: Smoothed values.
    """
    rolling = values.rolling(window, center=True, min_periods=1)
    return rolling.mean()


def create_rush_depth(frames: pd.DataFrame) -> pd.DataFrame:
    """Add `up`, yards toward the offense's backfield from the snap spot.

    Args:
        frames (pd.DataFrame): Rush frames with ts and x.

    Returns:
        pd.DataFrame: Frames with play_direction, x0 and up.
    """
    key_cols = ["game_id", "play_id", "nfl_id"]
    path = get_root_dir() / "data/player_play.csv"
    directions = pd.read_csv(path, usecols=key_cols + ["play_direction"])
    frames = frames.merge(directions, on=key_cols, how="inner")
    start = frames[frames["ts"] == 0][key_cols + ["x"]]
    start = start.rename(columns={"x": "x0"})
    frames = frames.merge(start, on=key_cols, how="inner")
    sign = np.where(frames["play_direction"] == "right", 1, -1)
    frames["up"] = -(frames["x"] - frames["x0"]) * sign
    return frames


def get_rush_frames(reps: pd.DataFrame) -> pd.DataFrame:
    """Game tracking for every rush rep, from the snap to 4 s.

    `up` is yards toward the offense's backfield from the snap spot. `tend`
    is the end of the dropback (throw, sack, run or interrupted pass) in
    seconds after the snap; NaN when no end event is tracked.

    Args:
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        pd.DataFrame: Frames with ts, tend, up and speed s.
    """
    # Load the game tracking for these reps.
    key_cols = ["game_id", "play_id", "nfl_id"]
    keys = reps[key_cols].drop_duplicates()
    tracking = get_season_tracking(keys)

    # Time each frame from the snap and find when the play ends.
    tracking["t"] = pd.to_datetime(tracking["time"])
    end_events = [
        "pass_forward", "qb_sack", "run", "autoevent_passinterrupted"
    ]
    events = find_play_events(tracking, ["ball_snap"] + end_events)
    tracking = tracking.merge(events, on=key_cols, how="inner")
    since_snap = tracking["t"] - tracking["ball_snap"]
    seconds = since_snap.dt.total_seconds()
    tracking["ts"] = (seconds * 10).round() / 10
    end_cols = [c for c in end_events if c in tracking.columns]
    first_end = tracking[end_cols].min(axis=1)
    tracking["tend"] = (first_end - tracking["ball_snap"]).dt.total_seconds()

    # Keep the first 4 s after the snap.
    in_window = (tracking["ts"] >= 0) & (tracking["ts"] <= 4.0)
    frames = tracking[in_window].sort_values(key_cols + ["ts"])
    frames.reset_index(drop=True, inplace=True)

    # Add rush depth. Speed s is already smoothed by the provider.
    frames = create_rush_depth(frames)
    frames = frames[key_cols + ["ts", "tend", "up", "s"]]

    rep_count = frames.groupby(key_cols).ngroups
    logging.info(f"Rush frames: {len(frames)} for {rep_count} reps")
    return frames


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def find_ols_residual(y: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Residual of y after an OLS fit on the design matrix plus an intercept.

    Args:
        y (np.ndarray): Response values.
        design (np.ndarray): Control columns (rows match y).

    Returns:
        np.ndarray: Residuals.
    """
    full = np.column_stack([np.ones(len(y)), design])
    coef = np.linalg.lstsq(full, y, rcond=None)[0]
    return y - full @ coef


def create_control_design(
    table: pd.DataFrame, extra: list, include_weight: bool = True
) -> np.ndarray:
    """Control matrix: draft-year dummies, Combine weight and extra columns.

    Args:
        table (pd.DataFrame): Rows to build controls for (must have
            draft_year and combine_weight).
        extra (list): Additional control column names.
        include_weight (bool): Whether Combine weight is a control.

    Returns:
        np.ndarray: Control matrix.
    """
    dummies = pd.get_dummies(
        table["draft_year"], prefix="year", drop_first=True
    )
    columns = [dummies.astype(float).values]
    if include_weight:
        weight = table[["combine_weight"]].values.astype(float)
        columns.append(weight)
    if len(extra) > 0:
        columns.append(table[extra].values.astype(float))
    return np.column_stack(columns)


def find_partial_rank_corr(
    table: pd.DataFrame,
    x: str,
    y: str,
    extra: list,
    include_weight: bool = True,
) -> dict:
    """Partial Spearman correlation of x and y with a 95% CI.

    The controls are weight and draft year plus any extra columns. The CI
    uses the Fisher z approximation with n − controls − 3 degrees of
    freedom.

    Args:
        table (pd.DataFrame): Player table.
        x (str): Predictor column.
        y (str): Outcome column.
        extra (list): Additional control columns.
        include_weight (bool): Whether Combine weight is a control.

    Returns:
        dict: rho, p (two-sided), n, lo, hi and controls (number of control
            columns; NaN when n is below MIN_N).
    """

    # Drop rows with missing values in the predictor, outcome or controls.
    required = [x, y, "combine_weight", "draft_year"] + extra
    data = table.dropna(subset=required)
    n = len(data)
    if n < int(os.getenv("MIN_N")):
        return {
            "rho": np.nan,
            "p": np.nan,
            "n": n,
            "lo": np.nan,
            "hi": np.nan,
            "controls": np.nan,
        }

    # Build controls and rank x, y
    design = create_control_design(data, extra, include_weight)
    x_ranks = data[x].rank().values
    y_ranks = data[y].rank().values
    
    # Find the residual of the ranks
    res_x = find_ols_residual(x_ranks, design)
    res_y = find_ols_residual(y_ranks, design)
    
    # Partial Spearman correlation
    rho = stats.pearsonr(res_x, res_y)[0]
    controls = design.shape[1]

    # Find the p value
    df = max(n - 2 - controls, 1)
    t_stat = abs(rho) * np.sqrt(df / max(1 - rho ** 2, 1e-12))
    p = 2 * stats.t.sf(t_stat, df)
    
    # 95% CI
    half_width = 1.96 / np.sqrt(max(n - controls - 3, 1))
    z = np.arctanh(rho)
    lo = np.tanh(z - half_width)
    hi = np.tanh(z + half_width)
    
    return {
        "rho": rho,
        "p": p,
        "n": n,
        "lo": lo,
        "hi": hi,
        "controls": controls,
    }


def create_standard_score(values: pd.Series) -> pd.Series:
    """Standardize a column to mean 0 and SD 1 over its non-missing values.

    Args:
        values (pd.Series): Values to standardize.

    Returns:
        pd.Series: Standardized values, NaN where the input is missing.
    """
    return (values - values.mean()) / values.std()


def create_component_scores(
    table: pd.DataFrame, components: dict
) -> pd.DataFrame:
    """Each component residualized on Combine weight, signed and z-scored.

    The residuals are pooled over draft years and signed so higher is more
    athletic.

    Args:
        table (pd.DataFrame): Player table holding the component columns.
        components (dict): column -> sign (+1 if higher is more athletic,
            −1 if lower is).

    Returns:
        pd.DataFrame: One column per component with enough players, aligned
            to table's index.
    """
    min_n = int(os.getenv("MIN_N"))
    scores = {}
    for column, sign in components.items():
        present = table[column].notna() & table["combine_weight"].notna()
        if present.sum() < min_n:
            continue
        # All classes are compared with each other: no year-to-year shift in
        # conditioning or timing is assumed.
        design = table.loc[present, ["combine_weight"]].values.astype(float)
        values = table.loc[present, column].values.astype(float)
        score = pd.Series(np.nan, index=table.index)
        score[present] = sign * find_ols_residual(values, design)
        scores[column] = create_standard_score(score)
    return pd.DataFrame(scores, index=table.index)


def create_composite(
    table: pd.DataFrame, components: dict, min_components: int
) -> pd.Series:
    """Equal-weight composite of weight-residualized, z-scored components.

    Args:
        table (pd.DataFrame): Player table holding the component columns.
        components (dict): column -> sign (+1 if higher is more athletic,
            −1 if lower is).
        min_components (int): Minimum non-missing components for a value.

    Returns:
        pd.Series: Composite aligned to table's index (NaN where too few
            components).
    """
    scores = create_component_scores(table, components)
    return create_composite_from_scores(scores, min_components)


def create_composite_from_scores(
    scores: pd.DataFrame, min_components: int
) -> pd.Series:
    """Equal-weight mean of component z-scores already built.

    Args:
        scores (pd.DataFrame): Output of create_component_scores.
        min_components (int): Minimum non-missing components for a value.

    Returns:
        pd.Series: Composite aligned to scores' index (NaN where too few
            components).
    """
    enough = scores.notna().sum(axis=1) >= min_components
    return scores.mean(axis=1).where(enough)


def find_pressure_split_half(reps: pd.DataFrame) -> Tuple[float, float, int]:
    """Odd vs even game split-half reliability of adjusted pressure rate.

    Games are split by dense game rank. The split uses the same reps and rep
    minimum as the main outcome window.

    Args:
        reps (pd.DataFrame): Output of get_rush_reps.

    Returns:
        Tuple[float, float, int]: Half-to-half Pearson r, its Spearman–Brown
            reliability and the number of players.
    """
    if os.getenv("MAIN_WINDOW") == "Rookie":
        reps = reps[reps["seasonNumber"] == 1]
        minimum = int(os.getenv("MIN_WINDOW_REPS"))
    else:
        minimum = int(os.getenv("MIN_REPS"))
    counts = reps.groupby("nfl_id").size()
    keep = counts[counts >= minimum].index
    kept = reps[reps["nfl_id"].isin(keep)]
    half_means = kept.groupby(["nfl_id", "half"])["pressureAdj"].mean()
    halves = half_means.unstack().dropna()
    r_half = stats.pearsonr(halves[0], halves[1])[0]
    reliability = 2 * r_half / (1 + r_half)
    return r_half, reliability, len(halves)


def find_reliability_table(
    dl: pd.DataFrame, reps: pd.DataFrame, sheet_scores: pd.DataFrame
) -> pd.DataFrame:
    """Reliability of the outcome and ABS, the disattenuated link and power.

    - Pressure rate: odd vs even games, Pearson r of half means,
      Spearman–Brown.
    - ABS: standardized Cronbach's alpha from the mean pairwise correlation
      of the 7 weight-residualized tests, among players with an ABS.
    - Disattenuated ρ = observed ρ / √(reliability of ABS × reliability of
      pressure).
    - Minimum detectable ρ at 80% power, two-sided α = 0.05, by Fisher z
      with n − k − 3 degrees of freedom.

    Args:
        dl (pd.DataFrame): DL player table with official tests,
            sheetComposite and the main pressure outcome.
        reps (pd.DataFrame): Output of get_rush_reps.
        sheet_scores (pd.DataFrame): The seven official tests'
            create_component_scores output, aligned to dl's index.

    Returns:
        pd.DataFrame: One row per quantity.
    """

    # Find the split-half reliability of pressure
    pressure = get_main_outcome()["pressure"]
    r_half, pressure_rel, half_n = find_pressure_split_half(reps)
    
    # Find Cronbach's alpha for the seven official tests
    has_abs = dl["sheetComposite"].notna()
    corr = sheet_scores[has_abs].corr()
    k = len(sheet_scores.columns)
    mean_r = (corr.values.sum() - k) / (k * (k - 1))
    alpha = k * mean_r / (1 + (k - 1) * mean_r)

    # Find the typical number of tests taken and the corresponding alpha
    in_sample = dl[pressure].notna() & dl["sheetComposite"].notna()
    taken = dl.loc[in_sample, list(sheet_scores)].notna()
    tests_taken = taken.sum(axis=1).mean()
    alpha_typical = (
        tests_taken * mean_r / (1 + (tests_taken - 1) * mean_r)
    )

    # Solve for the partial correlation of ABS to Expected Pressure
    main = find_partial_rank_corr(dl, "sheetComposite", pressure, [])
    
    # Find the minimum detectable correlation
    controls = main["controls"]
    z_power = 1.959964 + 0.841621
    detectable = np.tanh(z_power / np.sqrt(main["n"] - controls - 3))

    # Disattenuate the correlation by reliabilities of ABS and pressure
    disattenuated = main["rho"] / np.sqrt(alpha_typical * pressure_rel)
    abs_n = int(has_abs.sum())
    
    # Build output data
    rows = [
        {
            "quantity": "pressure rate split-half (Spearman–Brown)",
            "value": pressure_rel,
            "n": half_n,
            "note": f"half r {r_half:.3f}",
        },
        {
            "quantity": "ABS mean inter-test correlation",
            "value": mean_r,
            "n": abs_n,
            "note": "weight residuals, pairwise",
        },
        {
            "quantity": "ABS standardized alpha, 7 tests",
            "value": alpha,
            "n": abs_n,
            "note": "all seven tests",
        },
        {
            "quantity": "ABS standardized alpha, typical test count",
            "value": alpha_typical,
            "n": abs_n,
            "note": f"mean tests taken {tests_taken:.2f}",
        },
        {
            "quantity": "observed partial rho, ABS → pressure",
            "value": main["rho"],
            "n": main["n"],
            "note": "",
        },
        {
            "quantity": "disattenuated rho (typical-count alpha)",
            "value": disattenuated,
            "n": main["n"],
            "note": "observed / sqrt(rel_x rel_y)",
        },
        {
            "quantity": "minimum detectable rho (80% power, alpha 0.05)",
            "value": detectable,
            "n": main["n"],
            "note": f"{controls} controls",
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Specificity: every position group
# ---------------------------------------------------------------------------


def get_outcome_specs() -> list:
    """The play-level efficiency outcomes per position group.

    Positive is better after the sign flips.

    Args:
        None

    Returns:
        list: One dict per outcome with group, name, rep type, value column,
            context cells, minimum reps and direction.
    """
    route_context = ["route_ran", "season"]
    rush_context = ["lined_up_position", "dropbackBin", "season"]
    return [
        {
            "group": ["WR", "TE"],
            "name": "yardsPerRoute",
            "reps": "route",
            "value": "recYards",
            "context": route_context,
            "min_reps": 100,
            "higher_is_better": True,
        },
        {
            "group": ["WR", "TE"],
            "name": "targetRate",
            "reps": "route",
            "value": "targetFlag",
            "context": route_context,
            "min_reps": 100,
            "higher_is_better": True,
        },
        {
            "group": ["WR", "TE"],
            "name": "separation",
            "reps": "route",
            "value": "separation_at_pass_forward",
            "context": route_context,
            "min_reps": 100,
            "higher_is_better": True,
        },
        {
            "group": ["OL"],
            "name": "pressureAllowed",
            "reps": "passPro",
            "value": "pressureFlag",
            "context": rush_context,
            "min_reps": 100,
            "higher_is_better": False,
        },
        {
            "group": ["DL"],
            "name": "pressureRate",
            "reps": "passRush",
            "value": "pressureFlag",
            "context": rush_context,
            "min_reps": 75,
            "higher_is_better": True,
        },
        {
            "group": ["DL"],
            "name": "sackRate",
            "reps": "passRush",
            "value": "sackFlag",
            "context": rush_context,
            "min_reps": 75,
            "higher_is_better": True,
        },
        {
            "group": ["DL", "DB"],
            "name": "runTackleRate",
            "reps": "runDefense",
            "value": "tackleFlag",
            "context": ["lined_up_position", "season"],
            "min_reps": 75,
            "higher_is_better": True,
        },
        {
            "group": ["DB"],
            "name": "passTackleRate",
            "reps": "coverage",
            "value": "tackleFlag",
            "context": ["lined_up_position", "manFlag", "season"],
            "min_reps": 100,
            "higher_is_better": True,
        },
    ]


def get_all_player_play() -> pd.DataFrame:
    """Load player_play with Combine group, season and rep-type flags.

    Only the configured season types are kept. Missing tackle, sack and
    pressure fields mean nothing was credited on the rep, so flags are built
    with explicit conditions rather than fills.

    Args:
        None

    Returns:
        pd.DataFrame: Non-nullified player_play rows with group, season,
            value columns and rep_* flags.
    """
    # Load the three source files
    data_dir = get_root_dir() / "data"
    season_types = os.getenv("SEASON_TYPES").split(",")
    games = pd.read_csv(data_dir / "games.csv")
    games = games[["game_id", "season", "season_type"]]
    groups = pd.read_csv(data_dir / "combine_results.csv")
    groups = groups[["nfl_id", "combine_position"]]
    plays = pd.read_csv(data_dir / "player_play.csv", low_memory=False)
    
    # Attach season and position group
    plays = plays.merge(games, on="game_id", how="inner")
    plays = plays.merge(groups, on="nfl_id", how="inner")
    plays.rename(columns={"combine_position": "group"}, inplace=True)
    
    # Keep valid rows and add a dropback flag
    is_kept = (
        plays["season_type"].isin(season_types)
        & (plays["play_nullified_by_penalty"] != "Y")
    )
    plays = plays[is_kept]
    plays["dropback"] = plays["pass_result"].isin(["C", "I", "IN", "S", "R"])

    # Build dropback duration
    bins = pd.qcut(plays["dropback_duration"], 4, labels=False)
    plays["dropbackBin"] = np.where(bins.isna(), "none", bins.astype(str))
    
    # Label receiving value columns
    has_yards = plays["rec_yards"].notna()
    plays["recYards"] = np.where(has_yards, plays["rec_yards"], 0.0)
    plays["targetFlag"] = np.where(plays["target"].eq(True), 1, 0)
    
    # Pressure flags by position group with sack and tackle flags
    ol_pressure = np.where(plays["pressure_allowed"].eq(True), 1, 0)
    dl_pressure = np.where(plays["time_to_pressure"].notna(), 1, 0)
    plays["pressureFlag"] = np.select(
        [plays["group"] == "OL", plays["group"] == "DL"],
        [ol_pressure, dl_pressure],
        default=0,
    )
    plays["sackFlag"] = np.where(plays["sack"] > 0, 1, 0)
    tackled = (
        plays["tackle"].notna()
        | (plays["assist"] > 0)
        | (plays["tackle_for_loss"] > 0)
    )
    plays["tackleFlag"] = np.where(tackled, 1, 0)

    # Coverage flags
    is_man = plays["coverage_assignment"] == "MAN"
    plays["manFlag"] = np.where(is_man, "man", "zone")
    dropback = plays["dropback"]

    # Rep type flags
    plays["rep_route"] = dropback & plays["route_ran"].notna()
    plays["rep_passPro"] = dropback & plays["pressure_allowed"].notna()
    plays["rep_passRush"] = dropback & plays["unblocked_pressure"].notna()
    is_run_defender = plays["group"].isin(["DL", "DB"])
    plays["rep_runDefense"] = plays["pass_result"].isna() & is_run_defender
    coverage = (
        plays["coverage_assignment"].notna()
        & (plays["coverage_assignment"] != "NO_ASSIGNMENT")
    )
    plays["rep_coverage"] = dropback & coverage & (plays["group"] == "DB")
    logging.info(f"player_play rows for specificity: {len(plays)}")
    return plays


def create_outcome_rates(plays: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Average one context-adjusted outcome per player (positive = better).

    Args:
        plays (pd.DataFrame): Output of get_all_player_play.
        spec (dict): One outcome from get_outcome_specs.

    Returns:
        pd.DataFrame: nfl_id, group, value, reps and outcome for players
            with enough reps.
    """
    # Keep this outcome's reps for its position groups.
    is_rep = (
        plays[f"rep_{spec['reps']}"]
        & plays["group"].isin(spec["group"])
        & plays[spec["value"]].notna()
    )
    reps = plays[is_rep]
    reps["value"] = reps[spec["value"]].astype(float)

    # Subtract the context-cell mean so each rep is above or below expected.
    context = reps[spec["context"]].astype(str)
    keys = [context[c] for c in spec["context"]] + [reps["group"]]
    cell_mean = reps.groupby(keys)["value"].transform("mean")
    reps["adjusted"] = reps["value"] - cell_mean

    # Flip the sign so positive is always better.
    if not spec["higher_is_better"]:
        reps["adjusted"] = -reps["adjusted"]

    # Average per player and keep those with enough reps.
    player = reps.groupby(["nfl_id", "group"]).agg(
        value=("adjusted", "mean"), reps=("adjusted", "size")
    )
    player.reset_index(inplace=True)
    player = player[player["reps"] >= spec["min_reps"]]
    player["outcome"] = spec["name"]
    return player


def create_position_outcomes(plays: pd.DataFrame) -> pd.DataFrame:
    """Average every context-adjusted outcome per player (positive = better).

    Args:
        plays (pd.DataFrame): Output of get_all_player_play.

    Returns:
        pd.DataFrame: nfl_id, group, outcome, value and reps.
    """
    rows = []
    for spec in get_outcome_specs():
        try:
            player = create_outcome_rates(plays, spec)
            rows.append(player)
        except Exception as e:
            logging.error(
                f"Outcome {spec['name']} failed for groups {spec['group']}: "
                + str(e)
            )
            continue
    return pd.concat(rows, ignore_index=True)


def create_group_table(
    results: pd.DataFrame, wide: pd.DataFrame, group: str
) -> pd.DataFrame:
    """One position group's Combine rows with ABS and its outcomes.

    ABS is built within the group.

    Args:
        results (pd.DataFrame): combine_results.csv.
        wide (pd.DataFrame): Player outcomes, one column per outcome.
        group (str): Combine position group.

    Returns:
        pd.DataFrame: The group's players with sheetComposite and outcomes.
    """
    min_tests = int(os.getenv("MIN_TESTS"))
    components = get_sheet_components()
    table = results[results["combine_position"] == group]
    table = table.reset_index(drop=True)
    table["flyingThirty"] = table["forty"] - table["ten_yd_split"]
    composite = create_composite(table, components, min_tests)
    table["sheetComposite"] = composite
    group_outcomes = wide[wide["group"] == group]
    return table.merge(group_outcomes, on="nfl_id", how="left")


def find_specificity_table(outcomes: pd.DataFrame) -> pd.DataFrame:
    """ABS and the NGS athleticism score vs each group's outcomes.

    ABS is built within each group. p values are Holm-adjusted within each
    score's family of outcomes.

    Args:
        outcomes (pd.DataFrame): Output of create_position_outcomes.

    Returns:
        pd.DataFrame: One row per group × outcome × score.
    """
    # Load Combine results and pivot outcomes to one column each.
    results = pd.read_csv(get_root_dir() / "data/combine_results.csv")
    keys = ["nfl_id", "group", "outcome"]
    means = outcomes.groupby(keys)["value"].mean()
    wide = means.unstack("outcome").reset_index()
    scores = ["sheetComposite", "ngs_athleticism_score"]
    rows = []

    # Link ABS and NGS to each outcome within each position group.
    for group in ["DL", "OL", "WR", "TE", "DB"]:
        table = create_group_table(results, wide, group)
        in_group = outcomes["group"] == group
        names = sorted(outcomes.loc[in_group, "outcome"].unique())
        for name, score in itertools.product(names, scores):
            link = find_partial_rank_corr(table, score, name, [])
            row = {"group": group, "outcome": name, "score": score, **link}
            rows.append(row)

    # Holm-adjust p values within each score's family of outcomes.
    specificity = pd.DataFrame(rows)
    for score in specificity["score"].unique():
        family = (specificity["score"] == score) & specificity["p"].notna()
        p_values = specificity.loc[family, "p"]
        adjusted = multipletests(p_values, method="holm")[1]
        specificity.loc[family, "pHolm"] = adjusted
    return specificity


# ---------------------------------------------------------------------------
# Combine tracking: tracked start, turn load and braking
# ---------------------------------------------------------------------------


def get_attempt_key() -> list:
    """Columns that identify one Combine drill attempt.

    Args:
        None

    Returns:
        list: Key column names.
    """
    return ["draft_year", "event_id", "nfl_id", "drill_name", "attempt"]


def get_combine_frames(player_ids: pd.Series) -> pd.DataFrame:
    """Load every Combine tracking frame for the given players.

    Args:
        player_ids (pd.Series): nfl_id values to keep.

    Returns:
        pd.DataFrame: Player frames sorted by attempt and time.
    """
    tracking = pd.read_csv(get_root_dir() / "data/combine_tracking.csv")
    is_kept = (
        (tracking["entity_type"] == "PLAYER")
        & tracking["nfl_id"].isin(player_ids)
    )
    tracking = tracking[is_kept]
    tracking.sort_values(get_attempt_key() + ["time"], inplace=True)
    tracking.reset_index(drop=True, inplace=True)
    player_count = tracking["nfl_id"].nunique()
    drill_count = tracking["drill_name"].nunique()
    logging.info(
        f"Combine frames: {len(tracking)} for {player_count} players, "
        f"{drill_count} drills"
    )
    return tracking


def find_heading(attempt: pd.DataFrame) -> np.ndarray:
    """Unwrapped heading of one attempt in radians.

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames with dir.

    Returns:
        np.ndarray: Heading per frame, without 360° jumps.
    """
    radians = np.deg2rad(attempt["dir"].to_numpy())
    return np.unwrap(radians)


def find_turn_load_series(
    attempt: pd.DataFrame, speed: np.ndarray
) -> np.ndarray:
    """Speed × turn rate per frame: the centripetal acceleration (yd/s²).

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames with dir.
        speed (np.ndarray): Tracking speed s per frame.

    Returns:
        np.ndarray: Centripetal acceleration per frame.
    """
    heading = find_heading(attempt)
    turn_rate = np.abs(np.gradient(heading) / 0.1)
    return speed * turn_rate


def create_attempt_path(
    frames: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Trim an attempt to its movement and re-zero it at movement onset.

    Onset is the sub-frame moment speed first crosses ONSET_SPEED, so
    reaction to a cue is not part of the time. The path ends at the last
    frame above the onset speed.

    Args:
        frames (pd.DataFrame): One attempt's frames in time order.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray] | None: (time s, x yd,
            y yd) from onset, or None if the attempt barely moves.
    """
    onset_speed = float(os.getenv("ONSET_SPEED"))
    speed = frames["s"].values
    moving = np.where(speed > onset_speed)[0]
    if len(moving) < 5:
        return None
    onset = moving[0]
    last = moving[-1]
    first = max(onset - 1, 0)
    if onset > 0:
        rise = speed[onset] - speed[onset - 1]
        onset_frac = (onset_speed - speed[onset - 1]) / rise
        onset_time = (onset - 1 + onset_frac) / 10
    else:
        onset_time = 0.0
    x = frames["x"].values[first:last + 1]
    y = frames["y"].values[first:last + 1]
    time = np.arange(first, last + 1) / 10 - onset_time
    return time, x - x[0], y - y[0]


def find_mark_time(
    path: Tuple[np.ndarray, np.ndarray, np.ndarray], mark: float
) -> float:
    """Time from movement onset to the first crossing of a sprint mark.

    The run direction is the direction to the first point more than 3 yd
    from the start.

    Args:
        path (Tuple[np.ndarray, np.ndarray, np.ndarray]): (time, x, y) from
            create_attempt_path.
        mark (float): Sprint distance (yd).

    Returns:
        float: Time to the mark (s), NaN if it is not reached.
    """
    time, x, y = path
    points = np.c_[x, y]
    lead = np.where(np.hypot(x, y) > 3)[0]
    if len(lead) == 0:
        return np.nan
    first = points[lead[0]]
    axis = first / np.linalg.norm(first)
    fine_time = np.arange(0, time[-1], 0.01)
    along = np.interp(fine_time, time, points @ axis)
    done = np.where(along >= mark)[0]
    return fine_time[done[0]] if len(done) > 0 else np.nan


def find_move_window(speed: np.ndarray) -> Tuple[int, int] | None:
    """Frames from first movement to the last moving frame.

    Movement is > 1 yd/s; the window ends before a full second under
    1 yd/s.

    Args:
        speed (np.ndarray): Tracking speed s per 10 Hz frame.

    Returns:
        Tuple[int, int] | None: Start and end frame indices, or None if the
            player never moves.
    """
    moving = speed > 1.0
    if not moving.any():
        return None
    start = int(np.argmax(moving))
    end = start
    still = 0
    for i in range(start, len(speed)):
        if moving[i]:
            end = i
            still = 0
        else:
            still += 1
            if still >= 10:
                break
    return start, end


def find_attempt_turn_load(attempt: pd.DataFrame) -> float:
    """Turn load of one attempt: the 95th percentile of speed × turn rate.

    Only frames inside the move window and faster than 2 yd/s count.

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for one attempt.

    Returns:
        float: Turn load (yd/s²), NaN when the attempt barely moves.
    """
    speed = attempt["s"].to_numpy()
    if len(speed) < 10:
        return np.nan
    window = find_move_window(speed)
    if window is None or window[1] - window[0] < 5:
        return np.nan
    start, end = window
    load = find_turn_load_series(attempt, speed)
    index = np.arange(len(speed))
    fast = (index >= start) & (index <= end) & (speed > 2.0)
    if fast.sum() < 5:
        return np.nan
    return float(np.quantile(load[fast], 0.95))


def create_attempt_row(key: tuple, attempt: pd.DataFrame) -> dict:
    """Turn load for one attempt, plus the tracked 10-yard time on a forty.

    Args:
        key (tuple): Attempt key values (see get_attempt_key).
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for the attempt.

    Returns:
        dict: Attempt key, turnLoad and (forty only) trackTen.
    """
    row = dict(zip(get_attempt_key(), key))
    row["turnLoad"] = find_attempt_turn_load(attempt)
    if key[3] != "FORTY_YARD_DASH":
        return row
    path = create_attempt_path(attempt)
    if path is not None:
        row["trackTen"] = find_mark_time(path, 10.0)
    return row


def create_attempt_table(frames: pd.DataFrame) -> pd.DataFrame:
    """Turn load for every drill attempt and the tracked 10-yard time.

    Args:
        frames (pd.DataFrame): Output of get_combine_frames.

    Returns:
        pd.DataFrame: One row per attempt with turnLoad and, for the forty,
            trackTen.
    """
    attempt_key = get_attempt_key()
    rows = []
    for key, attempt in frames.groupby(attempt_key, sort=False):
        try:
            row = create_attempt_row(key, attempt)
            rows.append(row)
        except Exception as e:
            logging.error(
                f"Attempt failed for player {key[2]}, drill {key[3]}, "
                f"attempt {key[4]}: " + str(e)
            )
            continue
    attempts = pd.DataFrame(rows)
    player_count = attempts["nfl_id"].nunique()
    logging.info(
        f"Combine attempts: {len(attempts)} from {player_count} players"
    )
    return attempts


def create_player_tracking(attempts: pd.DataFrame) -> pd.DataFrame:
    """One row per player: best tracked 10-yard time and turn load by drill.

    Turn load is the median over a player's attempts at each drill.

    Args:
        attempts (pd.DataFrame): Output of create_attempt_table.

    Returns:
        pd.DataFrame: nfl_id, trackTen and {drill}__turnLoad columns.
    """
    forty = attempts[attempts["drill_name"] == "FORTY_YARD_DASH"]
    track_ten = forty.groupby("nfl_id")["trackTen"].min()
    loads = attempts.groupby(["nfl_id", "drill_name"])["turnLoad"].median()
    wide = loads.unstack("drill_name")
    wide.columns = [f"{drill}__turnLoad" for drill in wide.columns]
    table = pd.concat([track_ten, wide], axis=1)
    table.index.name = "nfl_id"
    table.reset_index(inplace=True)
    return table


def get_braking_drills() -> dict:
    """Drills that feed normalized braking, with their column labels.

    Args:
        None

    Returns:
        dict: Drill name -> label.
    """
    return {
        "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "WAVE",
        "FOUR_BAG_AGILITY_DRILL": "FOUR_BAG",
        "BODY_CONTROL_DRILL": "BODY_CONTROL",
    }


def get_wave_drill() -> str:
    """The Combine drill_name used as the wave drill, the source of turn load.

    Args:
        None

    Returns:
        str: The drill_name get_braking_drills labels WAVE.
    """
    drills = get_braking_drills()
    wave = [name for name, label in drills.items() if label == "WAVE"]
    return wave[0]


def find_plant_frames(
    speed: np.ndarray, start: int, end: int, plant_speed: float
) -> list:
    """Plant frames: local speed minima under plant_speed in the window.

    Minima within 3 frames of each other are merged into one plant.

    Args:
        speed (np.ndarray): Tracking speed s (yd/s).
        start (int): First moving frame.
        end (int): Last moving frame.
        plant_speed (float): Speed a minimum must fall under to count as a
            plant (yd/s).

    Returns:
        list: Plant frame indices in time order.
    """
    minima = []
    for i in range(start + 1, end):
        is_minimum = speed[i] <= speed[i - 1] and speed[i] <= speed[i + 1]
        if speed[i] < plant_speed and is_minimum:
            minima.append(i)
    merged = []
    for frame in minima:
        if merged and frame - merged[-1] <= 3:
            # Two minima this close are one plant; keep the slower frame.
            if speed[frame] < speed[merged[-1]]:
                merged[-1] = frame
            continue
        merged.append(frame)
    return merged


def find_turn_plants(
    attempt: pd.DataFrame, speed: np.ndarray, start: int, end: int
) -> list:
    """Cuts found from turn-rate peaks of at least 90°/s above 1 yd/s.

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for one attempt.
        speed (np.ndarray): Tracking speed s (yd/s).
        start (int): First moving frame.
        end (int): Last moving frame.

    Returns:
        list: Cut frame indices in time order.
    """
    heading = find_heading(attempt)
    turn_rate = np.degrees(np.abs(np.gradient(heading) / 0.1))
    plants = []
    for i in range(start + 1, end):
        is_peak = (
            turn_rate[i] >= turn_rate[i - 1]
            and turn_rate[i] >= turn_rate[i + 1]
        )
        if turn_rate[i] >= 90 and is_peak and speed[i] > 1.0:
            plants.append(i)
    return plants


def find_braking_events(
    attempt: pd.DataFrame, label: str, plant_speed: float
) -> list | None:
    """The legs of one attempt that end in a braking event.

    - Wave: the lateral shuffle legs that end before the release sprint's
      peak speed (at least 2).
    - Four-bag: every leg except the last run-out (at least 3 legs).
    - Body control: legs between plants; with fewer than 2 plants,
      turn-rate peaks of at least 90°/s above 1 yd/s mark the cuts. Every
      leg except the last (at least 2 legs).

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for one attempt.
        label (str): WAVE, FOUR_BAG or BODY_CONTROL.
        plant_speed (float): Plant speed threshold (yd/s).

    Returns:
        list | None: (leg start, leg end) frame pairs, or None if the
            attempt has too few events.
    """
    speed = attempt["s"].to_numpy()
    window = find_move_window(speed)
    if window is None or window[1] - window[0] < 8:
        return None
    start, end = window
    plants = find_plant_frames(speed, start, end, plant_speed)
    if label == "BODY_CONTROL" and len(plants) < 2:
        plants = find_turn_plants(attempt, speed, start, end)
    bounds = [start] + plants + [end]
    legs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 3]
    if label == "WAVE":
        peak = int(np.argmax(speed[start:end + 1])) + start
        events = [(a, b) for a, b in legs if b <= peak and b != end]
        return events if len(events) >= 2 else None
    if label == "FOUR_BAG":
        return legs[:-1] if len(legs) >= 3 else None
    return legs[:-1] if len(legs) >= 2 else None


def find_attempt_braking(
    attempt: pd.DataFrame,
    label: str,
    plant_speed: float,
    window_frames: int,
) -> dict | None:
    """Braking into each plant of one attempt: normalized, raw and hardest.

    For each event the window is the window_frames frames before the plant.
    Normalized braking is the peak deceleration in the window divided by the
    entry speed (peak speed in the window, floor 0.5 yd/s).

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for one attempt.
        label (str): WAVE, FOUR_BAG or BODY_CONTROL.
        plant_speed (float): Plant speed threshold (yd/s).
        window_frames (int): Frames before the plant searched for the peak
            deceleration.

    Returns:
        dict | None: normBrake (median over events, 1/s), rawBrake (mean
            for the wave, median otherwise, yd/s²) and hardBrake (max,
            yd/s²), or None if the attempt has too few events.
    """
    # Find the plants in this attempt.
    events = find_braking_events(attempt, label, plant_speed)
    if events is None:
        return None

    # Convert speed to deceleration.
    speed = attempt["s"].to_numpy()
    decel = -np.gradient(speed) / 0.1

    # Peak deceleration before each plant, raw and divided by entry speed.
    peaks = []
    normalized = []
    for a, b in events:
        window = np.arange(max(a, b - window_frames), b + 1)
        peak = decel[window].max()
        entry_speed = max(speed[window].max(), 0.5)
        peaks.append(peak)
        normalized.append(peak / entry_speed)

    # Summarize the plants: the wave uses the mean raw peak, other drills the
    # median.
    raw = np.mean(peaks) if label == "WAVE" else np.median(peaks)
    return {
        "normBrake": float(np.median(normalized)),
        "rawBrake": float(raw),
        "hardBrake": float(np.max(peaks)),
    }


def create_braking_table(
    frames: pd.DataFrame,
    plant_speed: float,
    window_frames: int,
) -> pd.DataFrame:
    """Per-player braking for the wave, four-bag and body-control drills.

    Each measure is the median over a player's attempts.

    Args:
        frames (pd.DataFrame): Output of get_combine_frames.
        plant_speed (float): Plant speed threshold (yd/s).
        window_frames (int): Braking window before each plant (frames).

    Returns:
        pd.DataFrame: nfl_id and {normBrake, rawBrake, hardBrake}__{drill
            label} columns.
    """
    # Keep the braking drills.
    drills = get_braking_drills()
    measures = ["normBrake", "rawBrake", "hardBrake"]
    drill_frames = frames[frames["drill_name"].isin(drills)]

    # Measure braking on every attempt.
    rows = []
    for key, attempt in drill_frames.groupby(get_attempt_key()):
        try:
            ordered = attempt.sort_values("time")
            label = drills[key[3]]
            braking = find_attempt_braking(
                ordered, label, plant_speed, window_frames
            )
            if braking is None:
                continue
            rows.append({"nfl_id": key[2], "drill": label, **braking})
        except Exception as e:
            logging.error(
                f"Braking failed for player {key[2]}, drill {key[3]}, "
                f"attempt {key[4]}: " + str(e)
            )
            continue

    # Take each player's median per drill and pivot to one column per measure
    # and drill.
    attempts = pd.DataFrame(rows)
    medians = attempts.groupby(["nfl_id", "drill"])[measures].median()
    medians.reset_index(inplace=True)
    wide = medians.pivot(index="nfl_id", columns="drill", values=measures)
    wide.columns = [f"{measure}__{drill}" for measure, drill in wide.columns]
    wide.reset_index(inplace=True)
    return wide


def find_shuttle_plant_braking(
    path: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """Mean peak deceleration into the shuttle's first two plants (yd/s²).

    The shuttle axis is the path's principal direction. Plant 1 is the
    farthest point on the first side before the player has come back 1 yd;
    plant 2 is the farthest point on the other side, found the same way.
    Each plant's braking is the peak deceleration of the 3-frame smoothed
    speed in the 0.6 s up to the plant.

    Args:
        path (Tuple[np.ndarray, np.ndarray, np.ndarray]): (time, x, y) from
            create_attempt_path.

    Returns:
        float: Mean braking over the two plants.
    """
    # Project the path onto the shuttle's main axis.
    time, x, y = path
    points = np.c_[x, y]
    centered = points - points.mean(axis=0)
    axis = np.linalg.svd(centered)[2][0]
    along = points @ axis
    beyond = np.where(np.abs(along) > 2)[0]
    signed = along * np.sign(along[beyond[0]])

    # Speed and deceleration along the path.
    step = np.hypot(np.gradient(x), np.gradient(y)) / 0.1
    speed = find_rolling_mean(pd.Series(step)).values
    decel = -np.gradient(speed) / 0.1

    # Plant 1: the farthest point before the player has come back 1 yd.
    back = np.where(np.maximum.accumulate(signed) - signed > 1.0)[0]
    first = int(np.argmax(signed[:back[0]]))
    # Plant 2: the same rule on the other side.
    reverse = -signed[first:]
    back_two = np.where(np.maximum.accumulate(reverse) - reverse > 1.0)[0]
    if len(back_two) > 0:
        second = first + int(np.argmax(reverse[:back_two[0]]))
    else:
        second = first + int(np.argmax(reverse))

    # Peak deceleration in the 0.6 s before each plant.
    braking = []
    for plant in [first, second]:
        in_window = (time >= time[plant] - 0.6) & (time <= time[plant])
        braking.append(decel[in_window].max())
    return float(np.mean(braking))


def find_forty_start_time(attempt: pd.DataFrame) -> float:
    """Onset-free forty start: time from the 1-yard to the 10-yard mark (s).

    Starting the clock at 1 yard removes the reaction and first-step onset,
    which the tracking can't time cleanly.

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for one forty.

    Returns:
        float: Seconds from 1 to 10 yards, NaN if the run never reaches
            10 yards.
    """
    x = attempt["x"].values - attempt["x"].values[0]
    y = attempt["y"].values - attempt["y"].values[0]
    lead = np.where(np.hypot(x, y) > 3)[0]
    if len(lead) == 0:
        return np.nan
    lead_x = x[lead[0]]
    lead_y = y[lead[0]]
    along = (x * lead_x + y * lead_y) / np.hypot(lead_x, lead_y)
    crossings = []
    for level in [1.0, 10.0]:
        index = np.where(along >= level)[0]
        if len(index) == 0 or index[0] == 0:
            return np.nan
        j = index[0]
        # Interpolate between the frames either side of the mark.
        step = along[j] - along[j - 1]
        fraction = (level - along[j - 1]) / step
        crossings.append((j - 1) / 10 + fraction * 0.1)
    return crossings[1] - crossings[0]


def create_score_input_row(key: tuple, attempt: pd.DataFrame) -> dict | None:
    """The WARP input from one forty (startTime) or shuttle (shuttleBrake).

    Args:
        key (tuple): Attempt key values (see get_attempt_key).
        attempt (pd.DataFrame): The attempt's frames.

    Returns:
        dict | None: nfl_id and the input, or None if the shuttle barely
            moves.
    """
    ordered = attempt.sort_values("time")
    if key[3] == "FORTY_YARD_DASH":
        start_time = find_forty_start_time(ordered)
        return {"nfl_id": key[2], "startTime": start_time}
    path = create_attempt_path(ordered)
    if path is None:
        return None
    shuttle_brake = find_shuttle_plant_braking(path)
    return {"nfl_id": key[2], "shuttleBrake": shuttle_brake}


def create_score_inputs(frames: pd.DataFrame) -> pd.DataFrame:
    """Per-player tracked WARP inputs: braking, shuttle and forty start.

    Args:
        frames (pd.DataFrame): Output of get_combine_frames.

    Returns:
        pd.DataFrame: nfl_id, braking columns, shuttleBrake (mean over
            attempts) and startTime (mean over attempts).
    """
    # Load the braking settings and keep the shuttle and forty attempts.
    plant_speed = float(os.getenv("PLANT_SPEED"))
    window_frames = int(os.getenv("BRAKE_WINDOW"))
    is_input = frames["drill_name"].isin(["SHORT_SHUTTLE", "FORTY_YARD_DASH"])

    # Measure shuttle braking and the forty start on each attempt.
    rows = []
    for key, attempt in frames[is_input].groupby(get_attempt_key()):
        try:
            row = create_score_input_row(key, attempt)
            if row is None:
                continue
            rows.append(row)
        except Exception as e:
            logging.error(
                f"Score input failed for player {key[2]}, drill {key[3]}, "
                f"attempt {key[4]}: " + str(e)
            )
            continue

    # Average each player's attempts.
    parts = pd.DataFrame(rows).groupby("nfl_id").agg(
        shuttleBrake=("shuttleBrake", "mean"),
        startTime=("startTime", "mean"),
    )
    parts.reset_index(inplace=True)

    # Add the drill braking table.
    braking = create_braking_table(frames, plant_speed, window_frames)
    inputs = braking.merge(parts, on="nfl_id", how="outer")

    braking_count = braking["nfl_id"].nunique()
    shuttle_count = parts["shuttleBrake"].notna().sum()
    start_count = parts["startTime"].notna().sum()
    logging.info(
        f"WARP inputs: braking {braking_count} players, shuttle "
        f"{shuttle_count}, forty start {start_count}"
    )
    return inputs


# ---------------------------------------------------------------------------
# Weight-Adjusted Rush Potential (WARP)
# ---------------------------------------------------------------------------


def create_standard_composite(parts: list) -> pd.Series:
    """Mean of component z-scores, re-standardized to mean 0 and SD 1.

    Args:
        parts (list): Component Series or DataFrames aligned to the player
            table.

    Returns:
        pd.Series: Standardized composite.
    """
    composite = pd.concat(parts, axis=1).mean(axis=1)
    return create_standard_score(composite)


def create_brake_composite(dl: pd.DataFrame, measure: str) -> pd.Series:
    """Braking composite: one measure from three drills plus shuttle braking.

    Args:
        dl (pd.DataFrame): Player table with {measure}__{drill} and
            shuttleBrake columns.
        measure (str): normBrake, rawBrake or hardBrake (or a sensitivity
            column prefix).

    Returns:
        pd.Series: Standardized composite (each part weight-residualized and
            z-scored first).
    """
    labels = get_braking_drills().values()
    columns = {f"{measure}__{label}": 1 for label in labels}
    drills = create_component_scores(dl, columns)
    shuttle_scores = create_component_scores(dl, {"shuttleBrake": 1})
    shuttle = shuttle_scores["shuttleBrake"]
    return create_standard_composite([drills, shuttle])


def create_score_parts(
    dl: pd.DataFrame, wave: str, sheet_scores: pd.DataFrame
) -> dict:
    """The building blocks every WARP variant is assembled from.

    Args:
        dl (pd.DataFrame): Player table with the sheet tests, tracked
            inputs, rushRole and the wave turn load.
        wave (str): Wave turn-load column.
        sheet_scores (pd.DataFrame): The seven official tests'
            create_component_scores output, aligned to dl's index.

    Returns:
        dict: tests (six z-scored tests besides the split), starts
            (official / interior / all / tracked10 start z), wave (z),
            brakes (raw / norm / hard composites), edge (bool) and enough
            (≥ MIN_TESTS official tests).
    """
    # Score the tracked components against weight.
    min_tests = int(os.getenv("MIN_TESTS"))
    tracked_components = {"startTime": -1, "trackTen": -1, wave: 1}
    tracked = create_component_scores(dl, tracked_components)

    # Start options. Missing tracked times fall back to the official split.
    edge = dl["rushRole"].fillna("EDGE") == "EDGE"
    official = sheet_scores["ten_yd_split"]
    has_start = tracked["startTime"].notna()
    start_all = tracked["startTime"].where(has_start, official)
    has_ten = tracked["trackTen"].notna()
    starts = {
        "official": official,
        "interior": official.where(edge, start_all),
        "all": start_all,
        "tracked10": tracked["trackTen"].where(has_ten, official),
    }

    # Braking options: raw, normalized and hardest-plant composites.
    brakes = {
        "raw": create_brake_composite(dl, "rawBrake"),
        "norm": create_brake_composite(dl, "normBrake"),
        "hard": create_brake_composite(dl, "hardBrake"),
    }

    # Bundle the parts the score variants draw from.
    return {
        "tests": sheet_scores.drop(columns=["ten_yd_split"]),
        "starts": starts,
        "wave": tracked[wave],
        "brakes": brakes,
        "edge": edge,
        "enough": sheet_scores.notna().sum(axis=1) >= min_tests,
    }


def create_score_variant(
    parts: dict,
    braking: str,
    start: str,
    wave: str,
    edge_braking: bool,
) -> pd.Series:
    """One equal-weight score variant from the WARP building blocks.

    Args:
        parts (dict): Output of create_score_parts.
        braking (str): none, raw, norm or hard.
        start (str): official, interior, all or tracked10.
        wave (str): none, once or edge2 (once for everyone plus a second
            copy for edge players).
        edge_braking (bool): Whether edge players' braking counts twice.

    Returns:
        pd.Series: Mean of the components, NaN where too few official tests.
    """
    start_score = parts["starts"][start].rename("start")
    columns = [parts["tests"], start_score]
    if wave in ["once", "edge2"]:
        columns.append(parts["wave"].rename("wave"))
    if wave == "edge2":
        edge_wave = parts["wave"].where(parts["edge"])
        columns.append(edge_wave.rename("waveEdge"))
    if braking != "none":
        brake = parts["brakes"][braking]
        columns.append(brake.rename("brake"))
        if edge_braking:
            edge_brake = brake.where(parts["edge"])
            columns.append(edge_brake.rename("brakeEdge"))
    components = pd.concat(columns, axis=1)
    return components.mean(axis=1).where(parts["enough"])


def create_component_table(dl: pd.DataFrame, parts: dict) -> pd.DataFrame:
    """Every player's WARP components as z-scores, in WARP order.

    Args:
        dl (pd.DataFrame): Player table with nfl_id, rushRole and WARP.
        parts (dict): Output of create_score_parts.

    Returns:
        pd.DataFrame: nfl_id, display_name, rushRole, WARP, the official
            split z and one z-score column per component (edge rushers' TL
            and BRK count twice in WARP).
    """
    table = dl[["nfl_id", "display_name", "rushRole", "WARP"]].copy()
    table["officialSplit"] = parts["starts"]["official"]
    table = pd.concat([table, parts["tests"]], axis=1)
    table["START"] = parts["starts"]["interior"]
    table["TL"] = parts["wave"]
    table["BRK"] = parts["brakes"]["norm"]
    return table


def get_ladder_specs() -> dict:
    """The score ladder and the WARP decomposition as variant specs.

    Each spec is (braking, start, wave, edge braking).

    Args:
        None

    Returns:
        dict: Label -> (kind, spec).
    """
    return {
        "ABS": ("ladder", ("none", "official", "none", False)),
        "ABS-W (+ wave turn load)": (
            "ladder", ("none", "official", "once", False)
        ),
        "ABS-W + braking": ("ladder", ("norm", "official", "once", False)),
        "WARP": ("ladder", ("norm", "interior", "edge2", True)),
        "WARP without braking": (
            "decomposition", ("none", "interior", "edge2", False)
        ),
        "WARP without wave": (
            "decomposition", ("norm", "interior", "none", True)
        ),
        "WARP without interior start": (
            "decomposition", ("norm", "official", "edge2", True)
        ),
        "WARP without edge double braking": (
            "decomposition", ("norm", "interior", "edge2", False)
        ),
        "WARP without edge double wave": (
            "decomposition", ("norm", "interior", "once", True)
        ),
    }


def create_score_menu(parts: dict) -> pd.DataFrame:
    """Every score variant in the validation menu.

    Braking (none / raw / norm / hard) × start (4) × wave (none / once /
    edge2) × edge braking (once / twice, only with braking) = 84 variants.

    Args:
        parts (dict): Output of create_score_parts.

    Returns:
        pd.DataFrame: One column per variant, named
            braking|start|wave|eb1/eb2.
    """
    options = itertools.product(
        ["none", "raw", "norm", "hard"],
        ["official", "interior", "all", "tracked10"],
        ["none", "once", "edge2"],
        [False, True],
    )
    menu = {}
    for braking, start, wave, edge_braking in options:
        if edge_braking and braking == "none":
            continue
        suffix = "eb2" if edge_braking else "eb1"
        name = f"{braking}|{start}|{wave}|{suffix}"
        menu[name] = create_score_variant(
            parts, braking, start, wave, edge_braking
        )
    return pd.DataFrame(menu)


# ---------------------------------------------------------------------------
# WARP evaluation
# ---------------------------------------------------------------------------


def create_base_design(rows: pd.DataFrame, classes: list) -> np.ndarray:
    """Draft-class indicator columns (no intercept) plus Combine weight.

    Args:
        rows (pd.DataFrame): Player rows with draft_year and combine_weight.
        classes (list): Draft classes to make indicators for.

    Returns:
        np.ndarray: Design matrix.
    """
    dummies = [(rows["draft_year"] == c).values.astype(float) for c in classes]
    weight = rows["combine_weight"].values.astype(float)
    return np.column_stack(dummies + [weight])


def find_fold_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_x: np.ndarray,
    test_x: np.ndarray,
    within: bool,
) -> np.ndarray:
    """Fit points ~ class + weight + scores on train and predict test.

    Within-class scoring (held-out class) drops the class effects and
    centers the test predictors on the test class; otherwise the test rows'
    own class effects from training are used.

    Args:
        train (pd.DataFrame): Training rows with points, draft_year and
            combine_weight.
        test (pd.DataFrame): Test rows with draft_year and combine_weight.
        train_x (np.ndarray): Training score columns (players × k).
        test_x (np.ndarray): Test score columns (players × k).
        within (bool): Whether the test class is unseen and scored within
            class.

    Returns:
        np.ndarray: Predictions for the test rows (centered within class
            when within is True).
    """
    classes = sorted(train["draft_year"].unique())
    base = create_base_design(train, classes)
    design = np.column_stack([base, train_x])
    points = train["points"].values.astype(float)
    coef = np.linalg.lstsq(design, points, rcond=None)[0]
    slopes = coef[len(classes):]
    test_weight = test["combine_weight"].values.astype(float)
    test_design = np.column_stack([test_weight, test_x])
    if within:
        test_design = test_design - test_design.mean(axis=0)
        return test_design @ slopes
    effects = [coef[classes.index(c)] for c in test["draft_year"]]
    class_effect = np.array(effects)
    return class_effect + test_design @ slopes


def find_loo_error(y: np.ndarray, design: np.ndarray) -> float:
    """Leave-one-out mean squared error of an OLS fit (hat-matrix shortcut).

    Args:
        y (np.ndarray): Outcome.
        design (np.ndarray): Design matrix (rows match y).

    Returns:
        float: LOO mean squared error.
    """
    inverse = np.linalg.pinv(design.T @ design)
    hat = np.einsum("ij,jk,ik->i", design, inverse, design)
    fitted = design @ (inverse @ (design.T @ y))
    residual = y - fitted
    return np.mean((residual / (1 - hat)) ** 2)


def find_loo_errors(
    y: np.ndarray, base: np.ndarray, scores: np.ndarray
) -> np.ndarray:
    """Leave-one-out error of y ~ base + score for each candidate score.

    Args:
        y (np.ndarray): Outcome for the training players.
        base (np.ndarray): Fixed design columns (class effects, weight) for
            the training players.
        scores (np.ndarray): Training players × candidate scores.

    Returns:
        np.ndarray: LOO mean squared error per candidate.
    """
    errors = np.empty(scores.shape[1])
    for j in range(scores.shape[1]):
        design = np.column_stack([base, scores[:, j]])
        errors[j] = find_loo_error(y, design)
    return errors


def create_class_folds(
    data: pd.DataFrame, repeat: int, rng: np.random.Generator
) -> np.ndarray:
    """Five folds stratified by draft class for one repeat.

    Args:
        data (pd.DataFrame): Player rows with draft_year.
        repeat (int): Repeat number (rotates fold labels).
        rng (np.random.Generator): Random generator.

    Returns:
        np.ndarray: Fold label per row.
    """
    folds = np.empty(len(data), dtype=int)
    for year in sorted(data["draft_year"].unique()):
        members = np.where(data["draft_year"] == year)[0]
        shuffled = rng.permutation(members)
        folds[shuffled] = (np.arange(len(members)) + repeat) % 5
    return folds


def find_reference_errors(
    train: pd.DataFrame, test: pd.DataFrame
) -> np.ndarray:
    """Squared errors of predicting each test player from his class mean.

    Class means come from the training rows.

    Args:
        train (pd.DataFrame): Training rows with draft_year and points.
        test (pd.DataFrame): Test rows with draft_year and points.

    Returns:
        np.ndarray: Squared error per test row.
    """
    class_means = train.groupby("draft_year")["points"].mean()
    expected = test["draft_year"].map(class_means).values
    return (test["points"].values - expected) ** 2


def find_fold_errors(
    train: pd.DataFrame, test: pd.DataFrame, column: str
) -> np.ndarray:
    """Squared errors on the test rows of points ~ class + weight + score.

    Args:
        train (pd.DataFrame): Training rows with points, draft_year,
            combine_weight and the score.
        test (pd.DataFrame): Test rows with the same columns.
        column (str): Score column.

    Returns:
        np.ndarray: Squared error per test row.
    """
    train_x = train[[column]].values
    test_x = test[[column]].values
    predicted = find_fold_predictions(train, test, train_x, test_x, False)
    return (test["points"].values - predicted) ** 2


def find_cv_errors(
    data: pd.DataFrame, columns: list, repeats: int, rng: np.random.Generator
) -> Tuple[dict, np.ndarray]:
    """Repeated class-stratified 5-fold squared errors for each score.

    The model is points ~ class + weight + score.

    Args:
        data (pd.DataFrame): Player rows with points, draft_year,
            combine_weight and the score columns (no missing values).
        columns (list): Score columns.
        repeats (int): Repeats of 5-fold CV.
        rng (np.random.Generator): Random generator.

    Returns:
        Tuple[dict, np.ndarray]: Per-player summed squared error per
            column, and the class-mean reference errors.
    """
    errors = {c: np.zeros(len(data)) for c in columns}
    reference = np.zeros(len(data))
    for repeat in range(repeats):
        folds = create_class_folds(data, repeat, rng)
        for fold in range(5):
            test_rows = np.where(folds == fold)[0]
            train_rows = np.where(folds != fold)[0]
            train = data.iloc[train_rows]
            test = data.iloc[test_rows]
            reference[test_rows] += find_reference_errors(train, test)
            for c in columns:
                errors[c][test_rows] += find_fold_errors(train, test, c)
    return errors, reference


def find_class_holdout_r2(data: pd.DataFrame, column: str) -> float:
    """Leave-one-class-out within-class R² of a fixed score.

    R² is pooled over the held-out classes.

    Args:
        data (pd.DataFrame): Player rows with points, draft_year,
            combine_weight and the score.
        column (str): Score column.

    Returns:
        float: Pooled within-class R².
    """
    actual = []
    predicted = []
    for year in sorted(data["draft_year"].unique()):
        train = data[data["draft_year"] != year]
        test = data[data["draft_year"] == year]
        train_x = train[[column]].values
        test_x = test[[column]].values
        prediction = find_fold_predictions(train, test, train_x, test_x, True)
        predicted.append(prediction)
        actual.append(test["points"].values - test["points"].mean())
    actual = np.concatenate(actual)
    predicted = np.concatenate(predicted)
    return 1 - ((actual - predicted) ** 2).sum() / (actual ** 2).sum()


def find_paired_gain(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    reference: np.ndarray,
    boots: list,
) -> dict:
    """Out-of-sample R² gain of score a over score b, paired bootstrap CI.

    Args:
        errors_a (np.ndarray): Per-player squared errors of score a.
        errors_b (np.ndarray): Per-player squared errors of score b.
        reference (np.ndarray): Per-player reference squared errors.
        boots (list): Bootstrap row-index arrays.

    Returns:
        dict: dR2, lo, hi (95% CI), pOneSided and dR2Drop3 (gain with the
            3 players a helps most removed).
    """
    gain = errors_b - errors_a
    draws = np.array([gain[i].sum() / reference[i].sum() for i in boots])
    most_helped = np.argsort(-gain)[:3]
    keep = np.setdiff1d(np.arange(len(gain)), most_helped)
    return {
        "dR2": gain.sum() / reference.sum(),
        "lo": np.percentile(draws, 2.5),
        "hi": np.percentile(draws, 97.5),
        "pOneSided": float(np.mean(draws <= 0)),
        "dR2Drop3": gain[keep].sum() / reference[keep].sum(),
    }


def get_score_sample(dl: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Players with pressure, weight, NGS and every listed score.

    Adds points (pressure rate × 100).

    Args:
        dl (pd.DataFrame): Player table.
        columns (list): Score columns that must be present.

    Returns:
        pd.DataFrame: The evaluation sample.
    """
    pressure = get_main_outcome()["pressure"]
    required = [pressure, "combine_weight", "ngs_athleticism_score"]
    data = dl.dropna(subset=required + columns).reset_index(drop=True)
    data["points"] = 100 * data[pressure]
    return data


def create_ladder_row(
    label: str,
    data: pd.DataFrame,
    errors: dict,
    reference: np.ndarray,
    boots: list,
) -> dict:
    """One score's ladder row: fit, rank link and gains vs NGS and WARP.

    Args:
        label (str): Score column (a ladder label or the NGS column).
        data (pd.DataFrame): The evaluation sample.
        errors (dict): Per-player squared errors by score.
        reference (np.ndarray): Per-player reference squared errors.
        boots (list): Bootstrap row-index arrays.

    Returns:
        dict: Score, kind, n, R2, heldOutR2, rho and the paired gains.
    """
    # This score's out-of-sample R², class-holdout R² and partial rank ρ.
    ngs = "ngs_athleticism_score"
    specs = get_ladder_specs()
    is_ngs = label == ngs
    link = find_partial_rank_corr(data, label, "points", [])
    row = {
        "score": "NGS athleticism" if is_ngs else label,
        "kind": "baseline" if is_ngs else specs[label][0],
        "n": len(data),
        "R2": 1 - errors[label].sum() / reference.sum(),
        "heldOutR2": find_class_holdout_r2(data, label),
        "rho": link["rho"],
    }

    # Gain over the NGS baseline.
    if not is_ngs:
        gain = find_paired_gain(errors[label], errors[ngs], reference, boots)
        row.update({f"{key}VsNGS": value for key, value in gain.items()})

    # WARP's gain over this score.
    if label != "WARP":
        gain = find_paired_gain(
            errors["WARP"], errors[label], reference, boots
        )
        row.update({
            "warpGainR2": gain["dR2"],
            "warpGainLo": gain["lo"],
            "warpGainHi": gain["hi"],
            "warpGainP": gain["pOneSided"],
            "warpGainDrop3": gain["dR2Drop3"],
        })
    return row


def find_score_ladder_table(
    dl: pd.DataFrame, repeats: int, bootstraps: int, seed: int
) -> pd.DataFrame:
    """Out-of-sample R² of the score ladder and the WARP decomposition.

    Each score is compared with NGS on the same players.

    Args:
        dl (pd.DataFrame): Player table with the ladder score columns (named
            by get_ladder_specs) and NGS.
        repeats (int): Repeats of 5-fold CV.
        bootstraps (int): Paired bootstrap draws.
        seed (int): Random seed.

    Returns:
        pd.DataFrame: One row per score: kind, R2, heldOutR2, rho, the
            score's gain over NGS (…VsNGS) and WARP's gain over the score
            (warpGain…).
    """
    columns = ["ngs_athleticism_score"] + list(get_ladder_specs())
    data = get_score_sample(dl, columns)
    rng = np.random.default_rng(seed)
    errors, reference = find_cv_errors(data, columns, repeats, rng)
    n = len(data)
    boots = [rng.integers(0, n, n) for _ in range(bootstraps)]
    rows = []
    for label in columns:
        row = create_ladder_row(label, data, errors, reference, boots)
        rows.append(row)
    return pd.DataFrame(rows)


def find_warp_link_table(dl: pd.DataFrame) -> pd.DataFrame:
    """WARP and NGS rank links with pressure on the WARP sample.

    These reuse the outcome WARP was built on, so they describe the score
    rather than test it.

    Args:
        dl (pd.DataFrame): Player table with WARP and NGS.

    Returns:
        pd.DataFrame: One row per score (partial Spearman with weight and
            draft year held fixed).
    """
    pressure = get_main_outcome()["pressure"]
    required = ["WARP", "ngs_athleticism_score", pressure]
    data = dl.dropna(subset=required)
    scores = [("WARP", "WARP"), ("ngs_athleticism_score", "NGS athleticism")]
    rows = []
    for score, label in scores:
        link = find_partial_rank_corr(data, score, pressure, [])
        rows.append({"score": label, "check": "main", **link})
    return pd.DataFrame(rows)


def find_menu_pick(train: pd.DataFrame, menu: list) -> str:
    """The menu variant with the lowest leave-one-out error on train.

    Args:
        train (pd.DataFrame): Training rows with points, draft_year,
            combine_weight and the menu columns.
        menu (list): Menu column names.

    Returns:
        str: The picked column.
    """
    classes = sorted(train["draft_year"].unique())
    base = create_base_design(train, classes)
    y = train["points"].values.astype(float)
    scores = train[menu].values.astype(float)
    loo = find_loo_errors(y, base, scores)
    return menu[int(np.argmin(loo))]


def find_nested_cv_errors(
    data: pd.DataFrame,
    fixed: dict,
    menu: list,
    repeats: int,
    rng: np.random.Generator,
) -> Tuple[dict, np.ndarray, list]:
    """Repeated 5-fold errors of the fixed scores and of nested selection.

    In each outer fold the menu variant with the lowest inner leave-one-out
    error on the training players is picked and scored on the test players.

    Args:
        data (pd.DataFrame): The evaluation sample with the menu columns.
        fixed (dict): Label -> fixed score column.
        menu (list): Menu column names.
        repeats (int): Outer repeats of 5-fold CV.
        rng (np.random.Generator): Random generator.

    Returns:
        Tuple[dict, np.ndarray, list]: Per-player squared errors by label,
            the class-mean reference errors and the picks.
    """
    # Running squared errors per score and for the mean-only reference.
    labels = list(fixed) + ["nested narrow"]
    errors = {label: np.zeros(len(data)) for label in labels}
    reference = np.zeros(len(data))
    picks = []

    # Pick the menu variant on the training folds only, then score every label
    # on the held-out fold.
    for repeat in range(repeats):
        folds = create_class_folds(data, repeat, rng)
        for fold in range(5):
            test_rows = np.where(folds == fold)[0]
            train_rows = np.where(folds != fold)[0]
            train = data.iloc[train_rows]
            test = data.iloc[test_rows]
            reference[test_rows] += find_reference_errors(train, test)
            chosen = dict(fixed)
            chosen["nested narrow"] = find_menu_pick(train, menu)
            pick = chosen["nested narrow"][2:]
            picks.append({"evaluation": "nested narrow", "variant": pick})
            for label, column in chosen.items():
                fold_errors = find_fold_errors(train, test, column)
                errors[label][test_rows] += fold_errors
    return errors, reference, picks


def find_nested_holdout_errors(
    data: pd.DataFrame, fixed: dict, menu: list
) -> Tuple[dict, np.ndarray, list]:
    """Honest class holdout: selection never sees the held-out class.

    Each draft class is held out in turn; the variant is picked on the
    other two classes only and scored within class.

    Args:
        data (pd.DataFrame): The evaluation sample with the menu columns.
        fixed (dict): Label -> fixed score column.
        menu (list): Menu column names.

    Returns:
        Tuple[dict, np.ndarray, list]: Per-player squared errors by label,
            the within-class actual values and the picks.
    """
    # Hold out each draft class: pick the menu variant on the other classes,
    # then predict it.
    actual = []
    predicted = {label: [] for label in list(fixed) + ["nested narrow"]}
    picks = []
    for year in sorted(data["draft_year"].unique()):
        train = data[data["draft_year"] != year]
        test = data[data["draft_year"] == year]
        actual.append(test["points"].values - test["points"].mean())
        chosen = dict(fixed)
        chosen["nested narrow"] = find_menu_pick(train, menu)
        evaluation = f"class holdout narrow ({year} held out)"
        pick = chosen["nested narrow"][2:]
        picks.append({"evaluation": evaluation, "variant": pick})
        for label, column in chosen.items():
            train_x = train[[column]].values
            test_x = test[[column]].values
            prediction = find_fold_predictions(
                train, test, train_x, test_x, True
            )
            predicted[label].append(prediction)

    # Squared prediction errors per score.
    actual = np.concatenate(actual)
    errors = {}
    for label, parts in predicted.items():
        errors[label] = (actual - np.concatenate(parts)) ** 2
    return errors, actual, picks


def create_nested_rows(
    evaluation: str, errors: dict, reference: np.ndarray, boots: list
) -> list:
    """Result rows for one nested evaluation: R² and gains vs NGS / ABS-W.

    Args:
        evaluation (str): Evaluation name.
        errors (dict): Per-player squared errors by label.
        reference (np.ndarray): Per-player reference squared errors.
        boots (list): Bootstrap row-index arrays.

    Returns:
        list: One dict per label.
    """
    rows = []
    for label in errors:
        r2 = 1 - errors[label].sum() / reference.sum()
        row = {
            "evaluation": evaluation,
            "score": label,
            "n": len(reference),
            "R2": r2,
        }
        for other in ["NGS", "ABS-W"]:
            if label == other:
                continue
            gain = find_paired_gain(
                errors[label], errors[other], reference, boots
            )
            suffix = other.replace("-", "")
            row.update({f"{key}Vs{suffix}": v for key, v in gain.items()})
        rows.append(row)
    return rows


def find_nested_score_tables(
    dl: pd.DataFrame,
    menu: pd.DataFrame,
    repeats: int,
    bootstraps: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Nested selection over the score menu vs fixed ABS, ABS-W, WARP, NGS.

    Two evaluations: repeated 5-fold CV with selection inside each training
    fold, and the honest class holdout with selection on the other two
    classes only.

    Args:
        dl (pd.DataFrame): Player table with ladder score columns and NGS.
        menu (pd.DataFrame): Score menu aligned to dl.
        repeats (int): Outer repeats of 5-fold CV.
        bootstraps (int): Paired bootstrap draws.
        seed (int): Random seed.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Results (evaluation, score, R2
            and gain vs NGS / ABS-W) and pick counts.
    """
    # Fixed scores and the menu of candidate variants.
    fixed = {
        "ABS": "ABS",
        "ABS-W": "ABS-W (+ wave turn load)",
        "WARP (fixed)": "WARP",
        "NGS": "ngs_athleticism_score",
    }
    prefixed = menu.add_prefix("N_")
    data = pd.concat([dl, prefixed], axis=1)
    data = get_score_sample(data, list(fixed.values()))
    menu_cols = [c for c in prefixed.columns if data[c].notna().all()]
    logging.info(
        f"Nested menu on {len(data)} players: {len(menu_cols)} variants"
    )

    # Repeated 5-fold CV with a nested pick.
    rng = np.random.default_rng(seed)
    cv_errors, reference, cv_picks = find_nested_cv_errors(
        data, fixed, menu_cols, repeats, rng
    )
    n = len(data)
    boots = [rng.integers(0, n, n) for _ in range(bootstraps)]
    cv_rows = create_nested_rows(
        "repeated 5-fold", cv_errors, reference, boots
    )

    # Draft-class holdout with a nested pick.
    holdout_errors, actual, holdout_picks = find_nested_holdout_errors(
        data, fixed, menu_cols
    )
    m = len(actual)
    holdout_boots = [rng.integers(0, m, m) for _ in range(bootstraps)]
    holdout_rows = create_nested_rows(
        "honest class holdout", holdout_errors, actual ** 2, holdout_boots
    )

    # Count how often each variant was picked.
    picks = pd.DataFrame(cv_picks + holdout_picks)
    picks = picks.groupby(["evaluation", "variant"]).size()
    picks = picks.rename("count").reset_index()
    picks.sort_values(
        ["evaluation", "count"], ascending=[True, False], inplace=True
    )
    return pd.DataFrame(cv_rows + holdout_rows), picks


def find_atypical_wave_players(frames: pd.DataFrame) -> list:
    """Players whose wave clips are all atypical.

    A clip is atypical with fewer than 2 shuffle legs before release, or
    under 5 s of movement.

    Args:
        frames (pd.DataFrame): Output of get_combine_frames.

    Returns:
        list: nfl_id values.
    """
    plant_speed = float(os.getenv("PLANT_SPEED"))
    wave = frames[frames["drill_name"] == get_wave_drill()]
    rows = []
    for key, attempt in wave.groupby(get_attempt_key()):
        attempt = attempt.sort_values("time")
        speed = attempt["s"].to_numpy()
        window = find_move_window(speed)
        events = find_braking_events(attempt, "WAVE", plant_speed)
        # Fewer than 2 shuffle legs: count the legs anyway for the duration
        # rule.
        legs = 0 if events is None else len(events)
        duration = 0.0
        if window is not None and window[1] - window[0] >= 8:
            duration = (window[1] - window[0]) / 10
        rows.append({"nfl_id": key[2], "legs": legs, "duration": duration})
    clips = pd.DataFrame(rows).groupby("nfl_id").agg(
        legs=("legs", "max"), duration=("duration", "max")
    )
    is_atypical = (clips["legs"] < 2) | (clips["duration"] < 5)
    return clips[is_atypical].index.tolist()


def create_sensitivity_variants(
    dl: pd.DataFrame, frames: pd.DataFrame, parts: dict
) -> Tuple[pd.DataFrame, dict, list]:
    """WARP under alternative braking definitions and without atypical waves.

    Args:
        dl (pd.DataFrame): Player table with WARP inputs.
        frames (pd.DataFrame): Output of get_combine_frames.
        parts (dict): Output of create_score_parts.

    Returns:
        Tuple[pd.DataFrame, dict, list]: Player table with the sensitivity
            braking columns, variant label -> score, and the atypical wave
            players.
    """
    # Braking settings to vary, one at a time.
    plant_speed = float(os.getenv("PLANT_SPEED"))
    window = int(os.getenv("BRAKE_WINDOW"))
    settings = {
        "plant speed 1.0 yd/s": (1.0, window),
        "plant speed 2.0 yd/s": (2.0, window),
        "braking window 0.4 s": (plant_speed, 4),
        "braking window 0.8 s": (plant_speed, 8),
    }

    # Rebuild the braking composite and WARP under each setting.
    labels = list(get_braking_drills().values())
    norm_cols = [f"normBrake__{label}" for label in labels]
    warp_spec = ("norm", "interior", "edge2", True)
    table = dl.copy()
    variants = {}
    for label, (speed, frames_back) in settings.items():
        braking = create_braking_table(frames, speed, frames_back)
        braking = braking[["nfl_id"] + norm_cols]
        prefix = f"sens{len(variants)}"
        braking.columns = ["nfl_id"] + [f"{prefix}__{d}" for d in labels]
        table = table.merge(braking, on="nfl_id", how="left")
        norm = create_brake_composite(table, prefix)
        changed = dict(parts)
        changed["brakes"] = {**parts["brakes"], "norm": norm}
        variants[label] = create_score_variant(changed, *warp_spec)

    # WARP with raw instead of normalized braking.
    raw_label = "raw braking (not normalized)"
    variants[raw_label] = create_score_variant(
        parts, "raw", "interior", "edge2", True
    )

    # WARP with atypical wave clips set missing.
    atypical = find_atypical_wave_players(frames)
    changed = dict(parts)
    is_typical = ~dl["nfl_id"].isin(atypical)
    changed["wave"] = parts["wave"].where(is_typical)
    wave_label = f"atypical wave clips set missing ({len(atypical)} players)"
    variants[wave_label] = create_score_variant(changed, *warp_spec)
    return table, variants, atypical


def find_score_sensitivity_table(
    dl: pd.DataFrame,
    frames: pd.DataFrame,
    parts: dict,
    repeats: int,
    bootstraps: int,
    seed: int,
) -> pd.DataFrame:
    """WARP under alternative braking definitions, scored like the ladder.

    Args:
        dl (pd.DataFrame): Player table with WARP inputs and NGS.
        frames (pd.DataFrame): Output of get_combine_frames.
        parts (dict): Output of create_score_parts.
        repeats (int): Repeats of 5-fold CV.
        bootstraps (int): Paired bootstrap draws.
        seed (int): Random seed.

    Returns:
        pd.DataFrame: One row per variant: R2, held-out class R2 and the
            gain vs NGS.
    """
    # Build the variants and the shared player sample.
    table, variants, atypical = create_sensitivity_variants(dl, frames, parts)
    for label, score in variants.items():
        table[label] = score.values
    ngs = "ngs_athleticism_score"
    columns = ["WARP", ngs] + list(variants)
    data = get_score_sample(table, columns)

    # Cross-validated errors and bootstrap resamples.
    rng = np.random.default_rng(seed)
    errors, reference = find_cv_errors(data, columns, repeats, rng)
    n = len(data)
    boots = [rng.integers(0, n, n) for _ in range(bootstraps)]

    # Fit and gain over NGS for WARP and each variant.
    rows = []
    for label in ["WARP"] + list(variants):
        row = {
            "variant": label,
            "n": n,
            "R2": 1 - errors[label].sum() / reference.sum(),
            "heldOutR2": find_class_holdout_r2(data, label),
        }
        gain = find_paired_gain(errors[label], errors[ngs], reference, boots)
        row.update({f"{key}VsNGS": value for key, value in gain.items()})
        rows.append(row)

    # Log which atypical wave players are in the sample.
    names = dl.set_index("nfl_id")["display_name"]
    in_sample = [i for i in atypical if i in data["nfl_id"].values]
    atypical_names = [names.get(i) for i in in_sample]
    logging.info(f"Atypical wave clips: {atypical_names} in the sample")
    return pd.DataFrame(rows)


def find_case_table(dl: pd.DataFrame, parts: dict) -> pd.DataFrame:
    """Rank movers: each sample player's WARP, NGS, ABS and pressure ranks.

    towardPressure is True when WARP moves the player toward his pressure
    rank relative to NGS.

    Args:
        dl (pd.DataFrame): Player table with WARP, ABS and NGS.
        parts (dict): Output of create_score_parts (for the braking and
            wave z-scores).

    Returns:
        pd.DataFrame: One row per sample player, sorted by rank move vs NGS
            (risers first).
    """
    # Add the braking and wave parts and keep players with both scores.
    data = dl.copy()
    data["brakeZ"] = parts["brakes"]["norm"]
    data["waveZ"] = parts["wave"]
    data = get_score_sample(data, ["WARP", "ABS"])

    # Rank players on each score and on pressure (1 = best).
    ranks = [
        ("WARP", "rankWARP"),
        ("ngs_athleticism_score", "rankNGS"),
        ("ABS", "rankABS"),
        ("points", "rankPressure"),
    ]
    for column, rank in ranks:
        data[rank] = data[column].rank(ascending=False).astype(int)

    # How far each player moves from NGS to WARP, and whether toward their
    # pressure rank.
    data["moveVsNGS"] = data["rankNGS"] - data["rankWARP"]
    move_sign = np.sign(data["moveVsNGS"])
    pressure_sign = np.sign(data["rankNGS"] - data["rankPressure"])
    data["towardPressure"] = move_sign == pressure_sign

    # Keep the case columns, sorted by the move.
    columns = [
        "nfl_id", "display_name", "rushRole", "draft_year", "rankWARP",
        "rankNGS", "rankABS", "rankPressure", "moveVsNGS", "towardPressure",
        "WARP", "ngs_athleticism_score", "brakeZ", "waveZ", "points",
    ]
    cases = data[columns].sort_values("moveVsNGS", ascending=False)
    return cases.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Wave traces (read by the writeup figures)
# ---------------------------------------------------------------------------


def find_wave_trace(attempt: pd.DataFrame) -> dict | None:
    """Per-frame quantities behind the wave turn load for one attempt.

    The turn load follows find_attempt_turn_load. The release is the last
    frame under 2 yd/s before the attempt's peak speed.

    Args:
        attempt (pd.DataFrame): Time-sorted 10 Hz frames for one wave
            attempt.

    Returns:
        dict | None: time, x, y, speed and load arrays, window and release
            frames, the turn load and the frames that set it.
    """
    # Find the movement window.
    speed = attempt["s"].to_numpy()
    window = find_move_window(speed)
    if window is None or window[1] - window[0] < 5:
        return None
    start, end = window

    # Turn load over the fast frames and its 95th percentile.
    load = find_turn_load_series(attempt, speed)
    index = np.arange(len(speed))
    fast = (index >= start) & (index <= end) & (speed > 2.0)
    if fast.sum() < 5:
        return None
    turn_load = float(np.quantile(load[fast], 0.95))

    # Release: the last slow frame before peak speed.
    peak = int(np.argmax(speed[start:end + 1])) + start
    slow = np.where(speed[start:peak] < 2.0)[0]
    release = start + int(slow[-1]) if len(slow) > 0 else start

    return {
        "time": (index - start) / 10,
        "x": attempt["x"].to_numpy(),
        "y": attempt["y"].to_numpy(),
        "speed": speed,
        "load": load,
        "fast": fast,
        "start": start,
        "end": end,
        "release": release,
        "turnLoad": turn_load,
        "top": fast & (load >= turn_load),
    }


def create_wave_traces(frames: pd.DataFrame) -> pd.DataFrame:
    """Wave traces for every scorable attempt.

    Args:
        frames (pd.DataFrame): Output of get_combine_frames.

    Returns:
        pd.DataFrame: nfl_id, turnLoad and the trace dict per attempt.
    """
    wave = frames[frames["drill_name"] == get_wave_drill()]
    rows = []
    for key, attempt in wave.groupby(get_attempt_key()):
        ordered = attempt.sort_values("time")
        trace = find_wave_trace(ordered)
        if trace is None:
            continue
        row = {"nfl_id": key[2], "turnLoad": trace["turnLoad"], "trace": trace}
        rows.append(row)
    return pd.DataFrame(rows)
