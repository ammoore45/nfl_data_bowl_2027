import logging
import os
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.interpolate import CubicSpline
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

import warp_functions as wf

pd.options.mode.chained_assignment = None


# ---------------------------------------------------------------------------
# Theme and layout
# ---------------------------------------------------------------------------


def get_theme() -> dict:
    """Colors keyed by role (blue / orange pass the all-pairs colorblind check on white).

    Args:
        None

    Returns:
        dict: Hex colors.
    """
    # Ink shades are for text, context through band are the gray layers, blue / navy / sky are the WARP shades and dexter marks the example.
    return {"ink": "#14202e", "ink2": "#5b6674", "context": "#b4bdc8", "grid": "#e7eaee", "axis": "#c3cad2", "surface": "#ffffff",
            "band": "#f3f5f8", "blue": "#2370cd", "navy": "#0f4a96", "sky": "#a9cdf6", "dexter": "#f47230"}


def update_fonts() -> None:
    """Register the Barlow files and set them, with the base text sizes, as matplotlib defaults.

    Args:
        None

    Returns:
        None
    """
    # Register the bundled font files so the figures don't depend on what is installed on the machine.
    for path in sorted((wf.get_root_dir() / "writeup/fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(str(path))
    theme = get_theme()
    # Mathtext also uses Barlow, so labels such as R² and ρ match the surrounding text.
    plt.rcParams.update({"font.family": ["Barlow", "DejaVu Sans"], "font.size": 11.5, "text.color": theme["ink"], "axes.labelcolor": theme["ink2"],
                         "xtick.color": theme["ink2"], "ytick.color": theme["ink2"], "mathtext.fontset": "custom", "mathtext.rm": "Barlow",
                         "mathtext.it": "Barlow", "mathtext.bf": "Barlow:bold"})


def create_canvas(size: Tuple[float, float], title: str, subtitle: str, note: str | None = None) -> plt.Figure:
    """Blank figure with a title-case title, a subtitle that says what is shown and an optional note for caveats.

    Args:
        size (Tuple[float, float]): Width and height in inches.
        title (str): Name of the figure, in title case.
        subtitle (str): What is plotted and how to read it.
        note (str | None): Caveats and method details.

    Returns:
        plt.Figure: The figure.
    """
    theme = get_theme()
    fig = plt.figure(figsize=size, facecolor=theme["surface"])
    height = size[1]
    # Header and note offsets are fixed in inches, so they sit in the same place on every figure height.
    fig.text(0.02, 1 - 0.17 / height, title, fontsize=19, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.56 / height, subtitle, fontsize=12, color=theme["ink2"], va="top", linespacing=1.35)
    if note is not None:
        fig.text(0.02, 0.12 / height, note, fontsize=9.5, color=theme["ink2"], va="bottom", linespacing=1.4)
    return fig


def create_panel(fig: plt.Figure, box: list, grid: str | None = "x") -> plt.Axes:
    """Axes at a position in inches, with no frame and a hairline grid on one axis.

    Args:
        fig (plt.Figure): The figure.
        box (list): Left, bottom, width, height in inches.
        grid (str | None): x, y or None.

    Returns:
        plt.Axes: The axes.
    """
    theme = get_theme()
    # Boxes are given in inches and converted to figure fractions, so margins match across figures of different sizes.
    width, height = fig.get_size_inches()
    ax = fig.add_axes([box[0] / width, box[1] / height, box[2] / width, box[3] / height])
    ax.set_facecolor("none")
    # No frame or tick marks: the hairline grid and zero lines carry the scale.
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=10.5)
    ax.set_axisbelow(True)
    if grid is not None:
        ax.grid(axis=grid, color=theme["grid"], linewidth=0.9)
    return ax


def save_writeup_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure to the writeup figure folder at 200 dpi.

    Args:
        fig (plt.Figure): The figure.
        name (str): File stem.

    Returns:
        None
    """
    path = wf.get_root_dir() / os.getenv("WRITEUP_FIGURE_DIR")
    os.makedirs(path, exist_ok=True)
    fig.savefig(path / f"{name}.png", dpi=200, facecolor=fig.get_facecolor())
    # Close each figure once saved so a full run doesn't hold every canvas in memory.
    plt.close(fig)
    logging.info(f"Writeup figure saved: {name}.png")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def get_writeup_tables() -> dict:
    """Read the pipeline exports the figures use and add each sample player's standardized scores.

    Args:
        None

    Returns:
        dict: players (all DL), cases (the analysis sample), components, reps, ladder, links, specificity and the nfl_id of the example and of
            the turn-load comparison player.
    """
    # Figures read the exported CSVs, not the in-memory frames, so they always show the same numbers as the writeup tables.
    output = wf.get_output_dir()
    names = {"players": "dl_players", "cases": "warp_cases", "components": "warp_components", "reps": "rush_reps", "ladder": "warp_ladder",
             "links": "warp_links", "specificity": "specificity"}
    tables = {key: pd.read_csv(output / f"{name}.csv") for key, name in names.items()}
    # The example and comparison players are named in .env. Look each nfl_id up once here for every figure.
    for key, variable in [("example", "EXAMPLE_PLAYER"), ("comparison", "TURN_LOAD_COMPARISON_PLAYER")]:
        is_player = tables["players"]["display_name"] == os.getenv(variable)
        tables[key] = int(tables["players"].loc[is_player, "nfl_id"].iloc[0])
    return tables


def find_class_pick_table(tables: dict) -> pd.DataFrame:
    """Every drafted DL in the example player's class with a pressure rate, flagged by whether he was picked ahead of the example.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        pd.DataFrame: One row per player in pick order with points (pressure vs expected per 100 rushes) and pickedAhead.
    """
    players = tables["players"]
    is_example = players["nfl_id"] == tables["example"]
    own_pick = players.loc[is_example, "draft_overall_pick"].iloc[0]
    own_year = players.loc[is_example, "draft_year"].iloc[0]
    # Only drafted players of the same class with a pressure rate, so everyone had the same seasons to rush.
    keep = players["pressureAll"].notna() & players["draft_overall_pick"].notna() & (players["draft_year"] == own_year)
    table = players[keep].sort_values("draft_overall_pick").reset_index(drop=True)
    # The pressureAll column is pressure minus expected per rush. Scale it to per 100 rushes.
    table["points"] = 100 * table["pressureAll"]
    table["pickedAhead"] = table["draft_overall_pick"] < own_pick
    return table


def find_expectation_matrix(tables: dict) -> pd.DataFrame:
    """The example player's rush reps by situation: how often he was expected to pressure and how often he did.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        pd.DataFrame: One row per alignment × passing down × reaction band with reps, pressures and the expected pressures.
    """
    own = tables["reps"][tables["reps"]["nfl_id"] == tables["example"]].copy()
    # The pressureAdj column is pressure minus the cell's expected rate, so subtracting it back recovers each rep's expected pressure.
    own["expected"] = own["pressure"] - own["pressureAdj"]
    matrix = own.groupby(["alignment", "passDown", "reactionBand"]).agg(reps=("pressure", "size"), pressures=("pressure", "sum"), expected=("expected", "sum"))
    matrix.reset_index(inplace=True)
    matrix["expectedRate"] = matrix["expected"] / matrix["reps"]
    return matrix


def find_fit_misses(tables: dict, score: str = "WARP") -> pd.DataFrame:
    """Leave-one-out misses: adjusted pressure minus the prediction from draft class, weight and one score.

    Args:
        tables (dict): Output of get_writeup_tables.
        score (str): Score column in the cases table (WARP or ngs_athleticism_score).

    Returns:
        pd.DataFrame: The WARP sample with points, predicted, miss, combine_weight and repsAll.
    """
    data = tables["cases"].merge(tables["players"][["nfl_id", "combine_weight", "repsAll", "rawPressureAll"]], on="nfl_id", how="inner")
    # Draft-class dummies take the place of an intercept, so each class gets its own baseline.
    design = pd.get_dummies(data["draft_year"]).astype(float)
    design["weight"] = data["combine_weight"]
    design["score"] = data[score]
    fit = sm.OLS(data["points"], design).fit()
    # The leave-one-out error is the residual divided by one minus the player's leverage.
    data["miss"] = fit.resid / (1 - fit.get_influence().hat_matrix_diag)
    data["predicted"] = data["points"] - data["miss"]
    return data


def find_large_sample_accuracy(tables: dict, min_reps: int) -> pd.DataFrame:
    """How well WARP and NGS do on the rushers with more than min_reps qualifying rushes.

    The leave-one-out predictions come from the full-sample fits, so only the scoring is restricted.

    Args:
        tables (dict): Output of get_writeup_tables.
        min_reps (int): Rush count a player must exceed.

    Returns:
        pd.DataFrame: One row per score with n, rho (partial Spearman, weight and class fixed), plainRho, looR2 and mae.
    """
    rows = []
    for score, label in [("WARP", "WARP"), ("ngs_athleticism_score", "NGS")]:
        data = find_fit_misses(tables, score)
        big = data[data["repsAll"] > min_reps]
        # The partial correlation always holds weight and draft class fixed; no extra controls are added here.
        partial = wf.find_partial_rank_corr(big, score, "points", [])
        rows.append({"score": label, "n": len(big), "rho": partial["rho"], "lo": partial["lo"], "hi": partial["hi"],
                     "plainRho": big[score].rank().corr(big["points"].rank()),
                     # Leave-one-out R² against the large-sample mean, so it scores only these players.
                     "looR2": 1 - (big["miss"] ** 2).sum() / ((big["points"] - big["points"].mean()) ** 2).sum(),
                     "mae": big["miss"].abs().mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def find_motivation_rows(tables: dict) -> pd.DataFrame:
    """The NGS athleticism score's link to every position group's per-play outcome, in display order with labels.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        pd.DataFrame: One row per group × outcome with rho, lo, hi, n, pHolm, groupLabel, outcomeLabel and y (row position).
    """
    groups = [("DL", "Defensive line"), ("OL", "Offensive line"), ("WR", "Wide receivers"), ("TE", "Tight ends"), ("DB", "Defensive backs")]
    labels = {"pressureRate": "Pressure rate", "sackRate": "Sack rate", "runTackleRate": "Run tackle rate", "pressureAllowed": "Pressures allowed",
              "separation": "Separation", "targetRate": "Target rate", "yardsPerRoute": "Yards per route", "passTackleRate": "Tackle rate in coverage"}
    # Fixed order within each group, so the DL pressure row always leads.
    order = ["pressureRate", "sackRate", "pressureAllowed", "separation", "targetRate", "yardsPerRoute", "passTackleRate", "runTackleRate"]
    ngs = tables["specificity"][tables["specificity"]["score"] == "ngs_athleticism_score"]
    rows = []
    y = 0.0
    for group, group_label in groups:
        in_group = ngs[ngs["group"] == group].copy()
        in_group["rank"] = in_group["outcome"].map(order.index)
        in_group = in_group.sort_values("rank")
        for _, row in in_group.iterrows():
            rows.append({**row.to_dict(), "groupLabel": group_label, "outcomeLabel": labels[row["outcome"]], "y": y})
            y -= 1
        # A half-row gap separates the position groups.
        y -= 0.6
    return pd.DataFrame(rows)


def create_motivation_figure(tables: dict) -> None:
    """The NGS athleticism score against 12 per-play outcomes at five positions: only DL pressure holds up.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Rows, and the one outcome that survives the Holm adjustment.
    theme = get_theme()
    rows = find_motivation_rows(tables)
    rows["survives"] = rows["pHolm"] < 0.05
    top = rows[rows["survives"]].iloc[0]

    # Canvas and titles.
    fig = create_canvas((11, 7.0), "The NGS Athleticism Score Correlation with Various Play Outcomes",
                        "Rank correlation of each player's score with his per-play results on his rookie contract, weight and draft class held fixed")

    # Dot-and-interval panel. Group and outcome labels sit left of the axes in inches, on each row.
    ax = create_panel(fig, [3.6, 1.35, 5.6, 4.7])
    inches = blended_transform_factory(fig.dpi_scale_trans, ax.transData)
    ax.axvline(0, color=theme["ink2"], linewidth=1, zorder=1)
    for group, members in rows.groupby("groupLabel", sort=False):
        ax.text(0.22, members["y"].iloc[0], group, transform=inches, ha="left", va="center", fontsize=12, fontweight="bold")
    for i, row in rows.iterrows():
        color = theme["blue"] if row["survives"] else theme["context"]
        weight = "bold" if row["survives"] else "regular"
        ax.plot([row["lo"], row["hi"]], [row["y"], row["y"]], color=color, linewidth=2.6 if row["survives"] else 2, solid_capstyle="round", zorder=2)
        ax.scatter(row["rho"], row["y"], s=150 if row["survives"] else 70, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(3.45, row["y"], row["outcomeLabel"], transform=inches, ha="right", va="center", fontsize=11.5, fontweight=weight)
        # Right column: ρ and the number of players, on each row.
        ax.text(9.55, row["y"], f"{row['rho']:+.2f}".replace("-", "−"), transform=inches, ha="right", va="center", fontsize=12 if row["survives"] else 11,
                fontweight=weight, color=theme["blue"] if row["survives"] else theme["ink"])
        ax.text(10.3, row["y"], f"{row['n']:.0f}", transform=inches, ha="right", va="center", fontsize=11, color=theme["ink2"])
    head = rows["y"].max() + 0.95
    ax.text(9.55, head, "ρ", transform=inches, ha="right", va="center", fontsize=11, color=theme["ink2"])
    ax.text(10.3, head, "Players", transform=inches, ha="right", va="center", fontsize=11, color=theme["ink2"])

    # Callout on the surviving row.
    # The callout sits above the dot, in the free space under the column headers.
    ax.annotate(f"Holm-adjusted p = {top['pHolm']:.3f}", (top["rho"], top["y"]), xytext=(0, 11), textcoords="offset points", ha="center",
                va="bottom", fontsize=10.5, color=theme["blue"])

    # Axes.
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(rows["y"].min() - 0.6, head + 0.1)
    ax.set_yticks([])
    ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6], ["−0.6", "−0.4", "−0.2", "0", "+0.2", "+0.4", "+0.6"])
    ax.set_xlabel("Partial Spearman ρ with the NGS athleticism score")

    # Save the figure.
    save_writeup_figure(fig, "fig1_motivation")


def create_hook_figure(tables: dict) -> None:
    """Dexter against the drafted DL of his own class: pressure vs expected in pick order, and his rank by draft, NGS, WARP and pressure.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Classmates picked ahead of Dexter and how many out-pressured him.
    theme = get_theme()
    table = find_class_pick_table(tables)
    is_example = table["nfl_id"] == tables["example"]
    own = table[is_example].iloc[0]
    ahead = table[table["pickedAhead"]]
    better = int((ahead["points"] > own["points"]).sum())
    higher_ngs = int((ahead["ngs_athleticism_score"] > own["ngs_athleticism_score"]).sum())
    # Spell out small counts so the title reads as a sentence.
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    year = int(own["draft_year"])
    outnumber = words.get(better, str(better)).capitalize()
    title = f"{words.get(len(ahead), len(ahead)).capitalize()} Tracked {year} Rushers Went before Dexter. Only {outnumber} Out-Pressure{'s' if better == 1 else ''} Him."

    # Ranks among the classmates with every score.
    ranked = table.merge(tables["cases"][["nfl_id", "WARP"]], on="nfl_id", how="inner", suffixes=("", "Case")).reset_index(drop=True)
    columns = [("draft_overall_pick", True, "Draft\norder"), ("ngs_athleticism_score", False, "NGS\nathleticism"), ("WARP", False, "WARP"),
               ("points", False, "NFL\npressure")]
    # Draft order ranks ascending (pick 1 is first). The scores and pressure rank descending (highest is first).
    ranks = np.column_stack([ranked[c].rank(ascending=up, method="min") for c, up, label in columns])

    # Canvas and titles.
    fig = create_canvas((11, 7.4), title,
                        f"Every {year} draft pick from the Combine DL pool with at least 50 qualifying rushes, so all have the same three seasons",
                        f"Right: the {len(ranked)} of these {len(table)} players with every score (the rest took fewer than three official tests); "
                        "ties share a rank. Pressure is measured against what the situation predicts.")

    # Left panel: each player's pressure vs expected, in pick order. Later picks are set apart by fading, not by a gap.
    ax = create_panel(fig, [2.95, 0.95, 3.45, 5.0])
    later = (~table["pickedAhead"] & ~is_example).values
    y = -np.arange(len(table), dtype=float)
    # Mixed transform: x in inches from the figure's left edge, y in data rows. The pick, name and NGS columns sit left of the axes
    # but stay on each player's row.
    inches = blended_transform_factory(fig.dpi_scale_trans, ax.transData)
    for yi, (i, row) in zip(y, table.iterrows()):
        out_pressures = row["pickedAhead"] and row["points"] > own["points"]
        # Orange for Dexter, blue for classmates picked ahead who out-pressure Dexter, gray for the rest. Later picks are faded.
        if is_example[i]:
            color, size, width = theme["dexter"], 95, 3
        elif out_pressures:
            color, size, width = theme["blue"], 55, 2
        else:
            color, size, width = theme["context"], 55, 2
        alpha = 0.55 if later[i] else 1.0
        ax.plot([0, row["points"]], [yi, yi], color=color, linewidth=width, solid_capstyle="round", alpha=alpha)
        ax.scatter(row["points"], yi, s=size, color=color, edgecolor="white", linewidth=1.5, zorder=4, alpha=alpha)
        weight = "bold" if is_example[i] else "regular"
        ink = theme["ink2"] if later[i] else theme["ink"]
        ax.text(0.62, yi, f"{row['draft_overall_pick']:.0f}", transform=inches, ha="right", va="center", fontsize=10.5, color=theme["ink2"],
                fontweight=weight)
        ax.text(0.74, yi, row["display_name"], transform=inches, ha="left", va="center", fontsize=10.5, color=ink, fontweight=weight)
        ax.text(2.55, yi, f"{row['ngs_athleticism_score']:.0f}", transform=inches, ha="center", va="center", fontsize=10.5,
                color=theme["dexter"] if is_example[i] else ink, fontweight=weight)
        if is_example[i] or out_pressures:
            ax.text(row["points"] + 0.4, yi, f"{row['points']:+.1f}", va="center", fontsize=10.5, fontweight="bold")
    ax.axvline(0, color=theme["ink2"], linewidth=1)
    ax.set_xlim(-9, 9)
    ax.set_ylim(y.min() - 0.8, 0.7)
    ax.set_xticks([-8, -4, 0, 4, 8], ["−8", "−4", "0", "+4", "+8"])
    ax.set_yticks([])
    ax.set_xlabel("Pressures per 100 rushes vs expected")
    ax.text(0.62, 1.0, "Pick", transform=inches, ha="right", va="bottom", fontsize=10.5, color=theme["ink2"])
    ax.text(2.55, 1.0, "NGS", transform=inches, ha="center", va="bottom", fontsize=10.5, color=theme["ink2"])

    # Right panel: Dexter's rank on draft order, NGS, WARP and pressure.
    ax = create_panel(fig, [7.0, 0.95, 3.65, 5.0], None)
    is_own = (ranked["nfl_id"] == tables["example"]).values
    # Classmates as thin gray lines underneath, then Dexter's line with the rank printed inside each marker.
    for line in ranks[~is_own]:
        ax.plot(range(4), line, color=theme["grid"], linewidth=1.5, zorder=1)
        ax.scatter(range(4), line, s=30, color=theme["context"], zorder=2, edgecolor="white", linewidth=1)
    line = ranks[is_own][0]
    ax.plot(range(4), line, color=theme["dexter"], linewidth=3.5, zorder=3, solid_joinstyle="round")
    ax.scatter(range(4), line, s=560, color=theme["dexter"], zorder=4, edgecolor="white", linewidth=2)
    for x, rank in enumerate(line):
        ax.text(x, rank, f"{rank:.0f}", ha="center", va="center", fontsize=12.5, fontweight="bold", color=theme["ink"], zorder=5)
    for x, (column, up, label) in enumerate(columns):
        ax.text(x, -0.25, label, ha="center", va="bottom", fontsize=11, fontweight="bold" if label == "WARP" else "medium", linespacing=1.05)
    ax.set_xlim(-0.4, 3.4)
    # Inverted y axis so rank 1 sits at the top.
    ax.set_ylim(len(ranked) + 0.7, 0.2)
    ax.set_xticks([])
    ax.set_yticks([1, 5, 10, len(ranked)], ["1st", "5th", "10th", f"{len(ranked)}th"])
    ax.set_xlabel(f"Dexter's rank among the {len(ranked)} with every score")

    # Save the figure and log the counts.
    save_writeup_figure(fig, "fig2_hook")
    logging.info(f"Hook: {len(ahead)} of the {year} class picked ahead, {better} better, {higher_ngs} with a higher NGS; "
                 f"ranks of {len(ranked)}: {dict(zip([c[0] for c in columns], line))}")


def create_matrix_figure(tables: dict) -> None:
    """Dexter's expected-pressure matrix: alignment × down by reaction time (the full context cell), each cell reading expected → actual pressures.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Expectation matrix and its totals.
    theme = get_theme()
    matrix = find_expectation_matrix(tables)
    bands = [("0.2", "≤ 0.2 s"), ("0.3", "0.3 s"), ("0.4", "0.4 s"), ("0.5", "0.5 s"), ("0.6+", "≥ 0.6 s")]
    # Rushes outside the five bands have no tracked reaction time. They get no column but still count in the totals.
    unused = matrix[~matrix["reactionBand"].isin([b for b, label in bands])]
    names = {"INTERIOR_LINE": "Interior", "EDGE": "Edge"}
    rows = [(alignment, down) for alignment in names for down in ["other", "pass"]]
    total_reps, total_pressures, total_expected = matrix["reps"].sum(), matrix["pressures"].sum(), matrix["expected"].sum()
    gap = total_pressures - total_expected
    gain = 100 * gap / total_reps
    matrix["over"] = matrix["pressures"] - matrix["expected"]

    # Situations with only a few rushes are printed small and gray, so the ones that decide the total stand out.
    min_cell_reps = 20

    # Canvas and titles. The note works the calculation through once, on the top-left cell, instead of in every cell.
    is_first = (matrix["alignment"] == rows[0][0]) & (matrix["passDown"] == rows[0][1]) & (matrix["reactionBand"] == bands[0][0])
    first = matrix[is_first].iloc[0]
    note = (f"Top-left cell: {first['reps']:.0f} rushes × {first['expectedRate']:.1%} average pressure rate = {first['expected']:.1f} expected. "
            f"He had {first['pressures']:.0f}.\n"
            "Average rate: all rushes in the same situation by the Combine linemen in the sample, 2023–25. Passing down: 3rd or 4th down with 5+ yards to go.\n"
            f"Small gray numbers: fewer than {min_cell_reps} rushes. Blank: no rushes. Cells may not add to the totals because of rounding.")
    if len(unused):
        note += f" Totals include {unused['reps'].sum():.0f} rush{'es' if unused['reps'].sum() != 1 else ''} without a tracked reaction time."
    fig = create_canvas((11, 6.2), "Dexter's Expected vs Actual Pressures by Situation",
                        "Each cell: expected → actual pressures. Blue is more than expected, gray is fewer", note)

    # Main grid: expected → actual pressures by alignment × down and reaction band.
    ax = create_panel(fig, [1.6, 1.45, 7.1, 3.3], None)
    # Diverging scale centered on zero. It runs to the largest gap in either direction, so no cell is clipped.
    cmap = LinearSegmentedColormap.from_list("over", ["#5b6674", "#b4bdc8", "#f3f5f8", "#a9cdf6", "#2370cd"])
    limit = matrix["over"].abs().max()
    for r, (alignment, down) in enumerate(rows):
        for c, (band, label) in enumerate(bands):
            cell = matrix[(matrix["alignment"] == alignment) & (matrix["passDown"] == down) & (matrix["reactionBand"] == band)]
            # A situation Dexter never rushed in gets a blank outlined cell.
            if len(cell) == 0:
                ax.add_patch(Rectangle((c + 0.02, r + 0.03), 0.96, 0.94, facecolor="white", edgecolor=theme["grid"], linewidth=0.9))
                continue
            cell = cell.iloc[0]
            share = (cell["over"] + limit) / (2 * limit)
            ax.add_patch(Rectangle((c + 0.02, r + 0.03), 0.96, 0.94, color=cmap(share)))
            is_large = cell["reps"] >= min_cell_reps
            # Text turns white on the darkest cells at either end of the scale.
            if abs(share - 0.5) > 0.38:
                text = "white"
            else:
                text = theme["ink"] if is_large else theme["ink2"]
            ax.text(c + 0.5, r + 0.5, f"{cell['expected']:.1f} → {cell['pressures']:.0f}", ha="center", va="center", fontsize=16 if is_large else 11.5,
                    fontweight="bold" if is_large else "regular", color=text)
    ax.set_xlim(0, len(bands))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(bands)) + 0.5, [label for band, label in bands])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)) + 0.5, [f"{names[alignment]},\n{'passing downs' if down == 'pass' else 'other downs'}" for alignment, down in rows])
    ax.tick_params(labelsize=11, colors=theme["ink"])
    ax.set_title("Time from the snap to his first movement", fontsize=11, color=theme["ink2"], pad=10)

    # Side panel: expected vs actual pressures per row, with the totals under them.
    side = create_panel(fig, [8.85, 0.85, 2.0, 3.9], None)
    side.set_xlim(0, 1)
    side.set_ylim(len(rows) * 3.9 / 3.3, 0)
    side.axis("off")
    side.text(0.24, -0.15, "Expected", ha="center", fontsize=11, color=theme["ink2"])
    side.text(0.76, -0.15, "Actual", ha="center", fontsize=11, color=theme["ink2"])
    for r, (alignment, down) in enumerate(rows):
        part = matrix[(matrix["alignment"] == alignment) & (matrix["passDown"] == down)]
        side.text(0.24, r + 0.5, f"{part['expected'].sum():.1f}", ha="center", va="center", fontsize=13)
        side.text(0.76, r + 0.5, f"{part['pressures'].sum():.0f}", ha="center", va="center", fontsize=13)
    side.plot([0.02, 0.98], [len(rows) + 0.05] * 2, color=theme["axis"], linewidth=1)
    side.text(0.24, len(rows) + 0.38, f"{total_expected:.1f}", ha="center", va="center", fontsize=14, fontweight="bold")
    side.text(0.76, len(rows) + 0.38, f"{total_pressures:.0f}", ha="center", va="center", fontsize=14, fontweight="bold")

    # Total line under the grid, level with the totals.
    total_y = (0.85 + 3.9 - (len(rows) + 0.38) * 3.3 / len(rows)) / 6.2
    fig.text(1.63 / 11, total_y, f"{total_pressures:.0f} actual − {total_expected:.1f} expected = {gap:+.1f} over {total_reps:.0f} rushes = {gain:+.1f} per 100 rushes",
             fontsize=13, fontweight="bold", va="center")

    # Save the figure and log the totals.
    save_writeup_figure(fig, "fig3_expected_matrix")
    logging.info(f"Matrix: {total_reps} reps, {total_pressures} pressures, {total_expected:.1f} expected, {gain:+.2f} per 100, {unused['reps'].sum()} untracked")


def get_wave_panels(tables: dict, frames: pd.DataFrame) -> list:
    """Wave traces for the example player and for the turn-load comparison player.

    Args:
        tables (dict): Output of get_writeup_tables.
        frames (pd.DataFrame): Output of wf.get_combine_frames.

    Returns:
        list: Dicts with name, color, trace and the rotated path (release sprint running up the page).
    """
    theme = get_theme()
    cases = tables["cases"]
    traces = wf.create_wave_traces(frames[frames["nfl_id"].isin(cases["nfl_id"])])
    # Each player's median turn load over wave attempts, as a percentile of the sample.
    load = traces.groupby("nfl_id")["turnLoad"].median()
    share = load.rank(pct=True)
    names = cases.set_index("nfl_id")["display_name"]
    panels = []
    for player, color in [(tables["example"], theme["dexter"]), (tables["comparison"], theme["ink2"])]:
        trace = traces.loc[traces["nfl_id"] == player, "trace"].iloc[0]
        start, end, release = trace["start"], trace["end"], trace["release"]
        # Shift the path to start at the origin and rotate it so the release sprint (release → end) points straight up.
        # The angle is measured clockwise from +y, as in the tracking data.
        angle = np.arctan2(trace["x"][end] - trace["x"][release], trace["y"][end] - trace["y"][release])
        dx, dy = trace["x"] - trace["x"][start], trace["y"] - trace["y"][start]
        panels.append({"name": names[player], "color": color, "trace": trace, "share": share[player],
                       "px": dx * np.cos(angle) - dy * np.sin(angle), "py": dx * np.sin(angle) + dy * np.cos(angle)})
    return panels


def create_wave_canvas(panels: list) -> Tuple[plt.Figure, list]:
    """Static parts of the turn-load figure: two drill paths on top and their turn-load traces below.

    Args:
        panels (list): Output of get_wave_panels.

    Returns:
        Tuple[plt.Figure, list]: The figure and, per player, the artists update_wave_frame moves.
    """
    # Canvas and titles.
    theme = get_theme()
    fig = create_canvas((11, 7.6), f"Wave Drill Turn Load: {' vs '.join(p['name'] for p in panels)}",
                        "Top: path seen from above, sprint-out at the top. Bottom: turn load at each moment (speed × turning rate)",
                        "Filled dots set the score: the hardest 5% of frames above 2 yd/s. The gray spikes are pivots below 2 yd/s, which don't count.")

    # One column per player. Moving parts start empty and update_wave_frame fills them.
    artists = []
    for i, panel in enumerate(panels):
        trace, left = panel["trace"], 0.75 + 5.25 * i
        start, end = trace["start"], trace["end"]

        # Top panel: the full path in gray and empty artists for the animation.
        ax = create_panel(fig, [left, 2.85, 4.7, 3.55], None)
        ax.plot(panel["px"][start:end + 1], panel["py"][start:end + 1], color=theme["grid"], linewidth=2.5, zorder=1)
        path = ax.plot([], [], color=panel["color"], linewidth=3, zorder=2, solid_capstyle="round")[0]
        tops = ax.scatter([], [], s=80, color=panel["color"], edgecolor=theme["ink"], linewidth=1.4, zorder=3)
        player = ax.scatter([], [], s=210, color=panel["color"], edgecolor="white", linewidth=2.2, zorder=5)
        ax.set_aspect("equal", adjustable="box", anchor="C")
        ax.set_xlim(-9.4, 9.4)
        ax.set_ylim(-5.2, 9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([6, 9], [-4.6, -4.6], color=theme["ink2"], linewidth=1.5)
        ax.text(7.5, -4.35, "3 yards", ha="center", va="bottom", fontsize=9.5, color=theme["ink2"])
        ax.text(-0.02, 1.0, panel["name"], transform=ax.transAxes, fontsize=14.5, fontweight="bold", va="top", ha="left")
        ax.text(-0.02, 0.925, f"Turn load {trace['turnLoad']:.1f} yd/s²", transform=ax.transAxes, fontsize=11.5, color=theme["ink2"], va="top", ha="left")

        # Bottom panel: turn load over time with the score threshold.
        low = create_panel(fig, [left, 0.95, 4.7, 1.7], "y")
        time = trace["time"]
        low.plot(time[start:end + 1], trace["load"][start:end + 1], color=theme["axis"], linewidth=1.8, zorder=1)
        # Frames below 2 yd/s are blanked, so the colored line only covers the frames that can count.
        counted = np.where(trace["fast"], trace["load"], np.nan)
        counts = low.plot([], [], color=panel["color"], linewidth=3, zorder=2, solid_capstyle="round")[0]
        # Dashed line at the player's turn-load score.
        low.axhline(trace["turnLoad"], color=theme["ink2"], linewidth=1.3, linestyle=(0, (5, 3)), zorder=1)
        dots = low.scatter([], [], s=48, color=panel["color"], edgecolor=theme["ink"], linewidth=1.2, zorder=4)
        cursor = low.axvline(0, color=theme["ink"], linewidth=1, zorder=3)
        low.set_xlim(0, 12.6)
        low.set_ylim(0, 9.4)
        low.set_yticks([0, 3, 6, 9])
        low.set_xlabel("Seconds from first movement")
        if i == 0:
            low.set_ylabel("Turn load (yd/s²)")

        # Keep the moving parts for update_wave_frame.
        artists.append({"path": path, "tops": tops, "player": player, "counts": counts, "counted": counted, "dots": dots, "cursor": cursor})
    return fig, artists


def update_wave_frame(step: int, panels: list, artists: list) -> list:
    """Move the turn-load figure to one 10 Hz frame.

    Args:
        step (int): Frames since first movement.
        panels (list): Output of get_wave_panels.
        artists (list): Artists from create_wave_canvas.

    Returns:
        list: The player markers.
    """
    for panel, art in zip(panels, artists):
        trace = panel["trace"]
        start = trace["start"]
        # The shorter rep holds on its last frame while the longer one finishes.
        now = min(start + step, trace["end"])
        art["path"].set_data(panel["px"][start:now + 1], panel["py"][start:now + 1])
        art["player"].set_offsets([[panel["px"][now], panel["py"][now]]])
        art["counts"].set_data(trace["time"][start:now + 1], art["counted"][start:now + 1])
        # Reveal the scoring frames (the hardest 5%) only once the rep has reached them.
        top = np.where(trace["top"])[0]
        top = top[top <= now]
        art["tops"].set_offsets(np.c_[panel["px"][top], panel["py"][top]])
        art["dots"].set_offsets(np.c_[trace["time"][top], trace["load"][top]])
        art["cursor"].set_xdata([trace["time"][now]] * 2)
    return [art["player"] for art in artists]


def create_turn_load_figures(tables: dict, frames: pd.DataFrame) -> None:
    """The wave-drill turn-load comparison as an animation and as a still of its last frame.

    Args:
        tables (dict): Output of get_writeup_tables.
        frames (pd.DataFrame): Output of wf.get_combine_frames.

    Returns:
        None
    """
    # The animation runs as long as the longer of the two reps.
    panels = get_wave_panels(tables, frames)
    steps = max(p["trace"]["end"] - p["trace"]["start"] for p in panels)
    fig, artists = create_wave_canvas(panels)
    # Hold the last frame for 3 seconds before the loop restarts. 10 fps matches the 10 Hz tracking, so it plays in real time.
    animation = FuncAnimation(fig, update_wave_frame, frames=list(range(steps + 1)) + [steps] * 30, fargs=(panels, artists), blit=False)
    path = wf.get_root_dir() / os.getenv("WRITEUP_FIGURE_DIR") / "fig4_turn_load.gif"
    animation.save(path, writer=PillowWriter(fps=10), dpi=100)
    plt.close(fig)
    # The still is the final frame drawn on a fresh canvas, saved as a PNG for readers who can't play the GIF.
    fig, artists = create_wave_canvas(panels)
    update_wave_frame(steps, panels, artists)
    save_writeup_figure(fig, "fig4_turn_load_still")
    logging.info(f"Turn load: {[(p['name'], round(p['trace']['turnLoad'], 1), round(p['share'], 2)) for p in panels]}")


def get_braking_panel(tables: dict, frames: pd.DataFrame) -> dict:
    """The example player's wave rep with its plants, braking windows and the path rotated so the first leg runs right.

    Args:
        tables (dict): Output of get_writeup_tables.
        frames (pd.DataFrame): Output of wf.get_combine_frames.

    Returns:
        dict: Speed, deceleration, time, rotated path, braking events and the rep's wave braking and sample percentile.
    """
    # Dexter's wave attempt, its plants and deceleration.
    plant_speed, window_frames = float(os.getenv("PLANT_SPEED")), int(os.getenv("BRAKE_WINDOW"))
    attempt = frames[(frames["nfl_id"] == tables["example"]) & (frames["drill_name"] == wf.get_wave_drill())].sort_values("time")
    events = wf.find_braking_events(attempt, "WAVE", plant_speed)
    speed = attempt["s"].to_numpy()
    # Frames are 0.1 s apart, so the per-frame speed change over 0.1 gives deceleration in yd/s².
    decel = -np.gradient(speed) / 0.1
    # Show the rep from the first braking window to 0.6 s (six frames) past the last plant.
    start, last = events[0][0], min(events[-1][1] + 6, len(speed) - 1)

    # Each plant's window, steepest frame and entry speed (floor 0.5 yd/s, as in wf.find_attempt_braking).
    plants = []
    for a, b in events:
        window = np.arange(max(a, b - window_frames), b + 1)
        steep = window[np.argmax(decel[window])]
        plants.append({"window": window, "plant": b, "steep": steep, "decel": decel[steep], "entry": max(speed[window].max(), 0.5)})

    # Rotate the path so the first shuffle leg runs to the right.
    x, y = attempt["x"].to_numpy(), attempt["y"].to_numpy()
    dx, dy = x - x[start], y - y[start]
    angle = np.arctan2(dy[events[0][1]], dx[events[0][1]])
    px, py = dx * np.cos(angle) + dy * np.sin(angle), -dx * np.sin(angle) + dy * np.cos(angle)
    # Mirror the path if needed so most of it sits above the first leg.
    if py[start:last + 1].mean() < 0:
        py = -py

    # A smooth trail: the path interpolated to five points per 10 Hz frame.
    frame = np.arange(len(speed))
    fine = np.linspace(start, last, (last - start) * 5 + 1)
    # Flag the fine points inside any braking window so the trail can draw them in orange.
    braked = np.zeros(len(fine), dtype=bool)
    for plant in plants:
        braked |= (fine >= plant["window"][0]) & (fine <= plant["plant"])

    # Where the example sits among the sample on wave braking.
    players = tables["players"]
    sample = players[players["nfl_id"].isin(tables["cases"]["nfl_id"])].set_index("nfl_id")["normBrake__WAVE"]
    # The rep's braking is the median plant ratio, the same summary the pipeline uses for the drill.
    braking = float(np.median([p["decel"] / p["entry"] for p in plants]))
    return {"name": tables["cases"].set_index("nfl_id").loc[tables["example"], "display_name"], "speed": speed, "time": (np.arange(len(speed)) - start) / 10,
            "px": px, "py": py, "start": start, "last": last, "plants": plants, "braking": braking, "share": sample.rank(pct=True)[tables["example"]],
            "fine": fine, "fine_x": CubicSpline(frame, px)(fine), "fine_y": CubicSpline(frame, py)(fine),
            "braked": braked}


def create_braking_sources(fig: plt.Figure, tables: dict, box: list) -> None:
    """Dot strip of each braking source and BRK in SD for weight: the example player against the other sample players.

    Args:
        fig (plt.Figure): The figure.
        tables (dict): Output of get_writeup_tables.
        box (list): Left, bottom, width, height in inches.

    Returns:
        None
    """
    theme = get_theme()
    # Score each braking source for weight the same way the WARP components are scored, then attach the blended BRK.
    players = tables["players"]
    sources = wf.create_component_scores(players, {"normBrake__WAVE": 1, "normBrake__FOUR_BAG": 1, "normBrake__BODY_CONTROL": 1, "shuttleBrake": 1})
    sources["BRK"] = players[["nfl_id"]].merge(tables["components"][["nfl_id", "BRK"]], on="nfl_id", how="left")["BRK"].values
    sample = players["nfl_id"].isin(tables["cases"]["nfl_id"])
    own = players["nfl_id"] == tables["example"]
    ax = create_panel(fig, box)
    rows = [("normBrake__WAVE", "Wave"), ("normBrake__FOUR_BAG", "Four-bag"), ("normBrake__BODY_CONTROL", "Body control"), ("shuttleBrake", "Short shuttle"), ("BRK", "BRK (average)")]
    for y, (column, label) in enumerate(rows):
        # Clip outliers to ±3 SD so they stay on the axis.
        others = sources.loc[sample & ~own, column].dropna().clip(-3, 3)
        ax.scatter(others, np.full(len(others), y), s=34, color=theme["context"], alpha=0.45, linewidth=0, zorder=2)
        value = sources.loc[own, column].iloc[0]
        ax.text(-3.35, y if pd.notna(value) else y - 0.13, label, ha="right", va="center", fontsize=11.5, fontweight="bold" if column == "BRK" else "medium")
        if pd.isna(value):
            ax.text(-3.35, y + 0.22, "no Dexter rep", ha="right", va="center", fontsize=9.5, color=theme["ink2"])
            continue
        ax.scatter(value, y, s=150, color=theme["dexter"], edgecolor="white", linewidth=2, zorder=4)
        ax.text(value, y - 0.36, f"{value:+.1f}".replace("-", "−").replace("+0.0", "0.0"), ha="center", va="center", fontsize=11.5, fontweight="bold")
    # Shade the BRK row to set the blend apart from its sources.
    ax.axhspan(3.5, 4.5, color=theme["band"], zorder=0)
    ax.axvline(0, color=theme["ink2"], linewidth=1, zorder=1)
    ax.set_xlim(-3.15, 3.15)
    ax.set_ylim(4.6, -0.7)
    ax.set_yticks([])
    ax.set_xticks([-2, 0, 2], ["−2", "0", "+2"])
    ax.set_xlabel("← eases in          stops hard →")
    # Panel heading, placed in inches above the box.
    width, height = fig.get_size_inches()
    fig.text(6.6 / width, (box[1] + box[3] + 0.75) / height, "Every Braking Source", fontsize=14.5, fontweight="bold", va="top", ha="left")
    fig.text(6.6 / width, (box[1] + box[3] + 0.47) / height, f"{len(tables['cases'])} rushers, SD from average for weight", fontsize=11.5, color=theme["ink2"], va="top", ha="left")
    logging.info(f"Braking sources, Dexter: {sources.loc[own].round(2).to_dict('records')}; wave middle half "
                 f"{players.loc[sample, 'normBrake__WAVE'].quantile([0.25, 0.75]).round(2).tolist()}")


def create_braking_canvas(panel: dict, tables: dict) -> Tuple[plt.Figure, dict]:
    """Static parts of the braking figure: the rep's path above its speed trace, and the source strip on the right.

    Args:
        panel (dict): Output of get_braking_panel.
        tables (dict): Output of get_writeup_tables.

    Returns:
        Tuple[plt.Figure, dict]: The figure and the artists update_braking_frame moves or reveals.
    """
    # Canvas and titles.
    theme = get_theme()
    fig = create_canvas((11, 7.6), "Dexter's Braking (BRK) in the Combine Drills",
                        "Left: Dexter's wave-drill shuffle seen from above, and his speed over time. Right: his braking in each drill against the other rushers",
                        "Braking = steepest slowdown (black line) ÷ entry speed (dashed) in the 0.6 s before each plant (orange trail, shaded band). The drill uses the\n"
                        "median plant. Wave, four-bag and body control use this ratio. The short shuttle uses raw deceleration.")
    start, last, speed, time = panel["start"], panel["last"], panel["speed"], panel["time"]
    px, py = panel["px"], panel["py"]

    # Top panel: the full path in gray, with the trail, plants and the player filled in by update_braking_frame.
    ax = create_panel(fig, [0.75, 3.95, 5.6, 1.85], None)
    ax.plot(px[start:last + 1], py[start:last + 1], color=theme["grid"], linewidth=2.5, zorder=1)
    # Braking segments sit on their own layer so the next leg, which runs back over the same line, can't hide them.
    trail = ax.add_collection(LineCollection([], color=theme["context"], linewidth=3, capstyle="round", joinstyle="round", zorder=2))
    brakes = ax.add_collection(LineCollection([], color=theme["dexter"], linewidth=3.5, capstyle="round", joinstyle="round", zorder=3))
    marks = ax.scatter([], [], s=90, color=theme["ink"], edgecolor="white", linewidth=1.5, zorder=4)
    player = ax.scatter([], [], s=210, color=theme["dexter"], edgecolor="white", linewidth=2.2, zorder=5)
    # Plant labels sit on the outside of the path, away from its centre, and appear once the rep reaches them.
    labels = []
    for k, plant in enumerate(panel["plants"]):
        b = plant["plant"]
        side = -1 if px[b] > np.median(px[start:last + 1]) else 1
        labels.append(ax.text(px[b] - side * 0.45, py[b], f"plant {k + 1}", ha="right" if side > 0 else "left", va="center", fontsize=10.5,
                              color=theme["ink2"], visible=False))
    # Fit the limits to the path with padding, at the panel's 5.6 × 1.85 inch shape so equal aspect leaves no dead space.
    width = px[start:last + 1].max() - px[start:last + 1].min() + 2.4
    height = width * 1.85 / 5.6
    middle_x, middle_y = (px[start:last + 1].max() + px[start:last + 1].min()) / 2, (py[start:last + 1].max() + py[start:last + 1].min()) / 2
    ax.set_xlim(middle_x - width / 2, middle_x + width / 2)
    ax.set_ylim(middle_y - height / 2, middle_y + height / 2)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_xticks([])
    ax.set_yticks([])
    # A 3-yard scale bar in the top-right corner.
    right, bottom = middle_x + width / 2 - 0.3, middle_y + height / 2 - 0.75
    ax.plot([right - 3, right], [bottom, bottom], color=theme["ink2"], linewidth=1.5)
    ax.text(right - 1.5, bottom + 0.2, "3 yards", ha="center", va="bottom", fontsize=9.5, color=theme["ink2"])
    fig.text(0.75 / 11, 6.5 / 7.6, f"{panel['name']}, Wave Drill", fontsize=14.5, fontweight="bold", va="top", ha="left")
    fig.text(0.75 / 11, 6.22 / 7.6, f"Wave braking {panel['braking']:.1f}, percentile {panel['share'] * 100:.0f} of the sample", fontsize=11.5,
             color=theme["ink2"], va="top", ha="left")

    # Bottom panel: speed over time, each plant's window, steepest slope and entry speed revealed as the rep reaches it.
    low = create_panel(fig, [0.75, 1.3, 5.6, 2.1], "y")
    low.plot(time[start:last + 1], speed[start:last + 1], color=theme["grid"], linewidth=2.2, zorder=1)
    trace = low.plot([], [], color=theme["dexter"], linewidth=3, solid_capstyle="round", zorder=3)[0]
    cursor = low.axvline(0, color=theme["ink"], linewidth=1, zorder=2)
    reveals = []
    for plant in panel["plants"]:
        window, b, steep = plant["window"], plant["plant"], plant["steep"]
        centre = (time[window[0]] + time[b]) / 2
        # The shade opens with the window. The slope, entry line, plant dot and ratio wait for the plant.
        shade = low.axvspan(time[window[0]], time[b], color=theme["band"], linewidth=0, zorder=0, visible=False)
        # A short tangent through the steepest frame, ±0.4 s, drawn at the measured deceleration.
        run = np.array([-0.4, 0.4])
        slope = low.plot(time[steep] + run, speed[steep] - plant["decel"] * run, color=theme["ink"], linewidth=1.4, zorder=4, visible=False)[0]
        entry = low.plot([time[window[0]], time[b]], [plant["entry"]] * 2, color=theme["ink2"], linewidth=1.3, linestyle=(0, (3, 2)), zorder=4,
                         visible=False)[0]
        dot = low.scatter(time[b], speed[b], s=70, color=theme["ink"], edgecolor="white", linewidth=1.5, zorder=5, visible=False)
        ratio = low.text(centre, 8.0, f"{plant['decel']:.1f} ÷ {plant['entry']:.1f}", ha="center", fontsize=10.5, color=theme["ink2"], visible=False)
        result = low.text(centre, 7.1, f"= {plant['decel'] / plant['entry']:.1f}", ha="center", fontsize=13.5, fontweight="bold", visible=False)
        reveals.append({"open": window[0], "close": b, "shade": shade, "at_close": [slope, entry, dot, ratio, result]})
    low.set_ylim(0, 8.8)
    low.set_xlim(0, time[last])
    low.set_yticks([0, 2, 4, 6])
    low.set_ylabel("Speed (yd/s)")
    low.set_xlabel("Seconds from first movement")

    # Right panel: the static source strip.
    create_braking_sources(fig, tables, [7.75, 1.3, 3.0, 4.2])
    return fig, {"trail": trail, "brakes": brakes, "marks": marks, "player": player, "labels": labels, "trace": trace, "cursor": cursor,
                 "reveals": reveals}


def update_braking_frame(step: int, panel: dict, artists: dict) -> list:
    """Move the braking figure to one 10 Hz frame.

    Args:
        step (int): Frames since first movement.
        panel (dict): Output of get_braking_panel.
        artists (dict): Artists from create_braking_canvas.

    Returns:
        list: The player marker.
    """
    theme = get_theme()
    start = panel["start"]
    now = min(start + step, panel["last"])
    seen = np.arange(start, now + 1)
    px, py, speed, time = panel["px"], panel["py"], panel["speed"], panel["time"]
    # Trail segments up to now, split into braking and the rest.
    drawn = int(np.searchsorted(panel["fine"], now, side="right"))
    points = np.c_[panel["fine_x"][:drawn], panel["fine_y"][:drawn]]
    segments = np.stack([points[:-1], points[1:]], axis=1) if drawn > 1 else np.empty((0, 2, 2))
    braked = panel["braked"][:len(segments)]
    artists["trail"].set_segments(segments[~braked])
    artists["brakes"].set_segments(segments[braked])
    artists["player"].set_offsets([[px[now], py[now]]])
    # Plant markers and labels for the plants already passed.
    done = [p["plant"] for p in panel["plants"] if p["plant"] <= now]
    artists["marks"].set_offsets(np.c_[px[done], py[done]] if done else np.empty((0, 2)))
    for label, plant in zip(artists["labels"], panel["plants"]):
        label.set_visible(plant["plant"] <= now)
    artists["trace"].set_data(time[seen], speed[seen])
    artists["cursor"].set_xdata([time[now]] * 2)
    # Open each window's shade on entry and show its measurements at the plant.
    for reveal in artists["reveals"]:
        reveal["shade"].set_visible(reveal["open"] <= now)
        for artist in reveal["at_close"]:
            artist.set_visible(reveal["close"] <= now)
    return [artists["player"]]


def create_braking_figures(tables: dict, frames: pd.DataFrame) -> None:
    """The braking figure as an animation of the example player's wave rep and as a still of its last frame.

    Args:
        tables (dict): Output of get_writeup_tables.
        frames (pd.DataFrame): Output of wf.get_combine_frames.

    Returns:
        None
    """
    panel = get_braking_panel(tables, frames)
    steps = panel["last"] - panel["start"]
    fig, artists = create_braking_canvas(panel, tables)
    # Hold the last frame for 3 seconds before the loop restarts. 10 fps plays the 10 Hz rep in real time.
    animation = FuncAnimation(fig, update_braking_frame, frames=list(range(steps + 1)) + [steps] * 30, fargs=(panel, artists), blit=False)
    path = wf.get_root_dir() / os.getenv("WRITEUP_FIGURE_DIR") / "fig5_braking.gif"
    animation.save(path, writer=PillowWriter(fps=10), dpi=150)
    plt.close(fig)
    # The still is the final frame drawn on a fresh canvas.
    fig, artists = create_braking_canvas(panel, tables)
    update_braking_frame(steps, panel, artists)
    save_writeup_figure(fig, "fig5_braking_still")
    logging.info(f"Braking rep, {panel['name']}: {[round(p['decel'] / p['entry'], 2) for p in panel['plants']]}, wave {panel['braking']:.2f}, "
                 f"percentile {panel['share']:.2f}")


def create_profile_figure(tables: dict) -> None:
    """Dexter's WARP profile: each component against the other sample players, averaging to his score.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Dexter's component scores, raw values and wave turn load.
    theme = get_theme()
    table = tables["components"]
    sample = table[table["nfl_id"].isin(tables["cases"]["nfl_id"])]
    own = sample[sample["nfl_id"] == tables["example"]].iloc[0]
    raw = tables["players"][tables["players"]["nfl_id"] == tables["example"]].iloc[0]
    # The raw turn load is the median over Dexter's wave attempts, read from the attempt export.
    load = pd.read_csv(wf.get_output_dir() / "combine_attempts.csv")
    load = load[(load["nfl_id"] == tables["example"]) & (load["drill_name"] == wf.get_wave_drill())]["turnLoad"].median()
    rows = [("flyingThirty", "Flying 30", f"{raw['flyingThirty']:.2f} s"), ("three_cone", "3-cone", f"{raw['three_cone']:.2f} s"),
            ("vertical", "Vertical", f"{raw['vertical']:.0f} in"), ("broad_jump", "Broad jump", f"{raw['broad_jump']:.0f} in"),
            ("bench_reps", "Bench press", f"{raw['bench_reps']:.0f} reps"), ("short_shuttle", "Short shuttle", "did not run"),
            ("START", "START", f"{raw['startTime']:.2f} s"), ("TL", "Turn load", f"{load:.1f} yd/s²"), ("BRK", "Braking", "4-drill blend")]
    # Missing components (the untaken shuttle) don't enter WARP, so they are left out of the mean too.
    values = [own[c] for c, label, text in rows if pd.notna(own[c])]

    # Canvas and titles.
    fig = create_canvas((11, 6.6), "Gervon Dexter's WARP Components",
                        f"Each WARP component in SD from average for his weight. Pale dots: the other {len(sample) - 1} rushers in the sample",
                        f"WARP is the plain average of the {len(values)} filled values. The official 10-yard split ({raw['ten_yd_split']:.2f} s, "
                        f"{own['officialSplit']:+.1f}) is replaced by START for interior linemen.".replace("-1", "−1"))

    # One row per component, with a gap before the movement metrics.
    ax = create_panel(fig, [3.5, 0.85, 7.0, 4.75])
    y, position = [], 0.0
    for i in range(len(rows)):
        position += 1.75 if i == 6 else 1.0
        y.append(position)
    ax.axhspan(y[6] - 0.62, y[8] + 0.62, color=theme["band"], zorder=0)

    # Each row: the sample in gray, Dexter's bar and value.
    for yi, (column, label, text) in zip(y, rows):
        others = sample.loc[sample["nfl_id"] != tables["example"], column].dropna().clip(-3, 3)
        ax.scatter(others, np.full(len(others), yi), s=42, color=theme["context"], alpha=0.45, linewidth=0, zorder=2)
        ax.text(-4.95, yi, label, ha="left", va="center", fontsize=12.5, fontweight="bold" if yi >= y[6] else "medium")
        ax.text(-3.3, yi, text, ha="right", va="center", fontsize=11.5, color=theme["ink2"])
        # A missing component keeps its label and raw value but gets no bar.
        if pd.isna(own[column]):
            continue
        ax.plot([0, own[column]], [yi, yi], color=theme["dexter"], linewidth=3.5, zorder=3, solid_capstyle="butt")
        ax.scatter(own[column], yi, s=190, color=theme["dexter"], edgecolor="white", linewidth=2, zorder=4)
        # The value label sits past the bar's end, with a backing box so the gray dots don't show through.
        ax.text(own[column] + (0.2 if own[column] >= 0 else -0.2), yi - 0.02, f"{own[column]:+.1f}".replace("-", "−").replace("+0.0", "0.0"), zorder=5,
                ha="left" if own[column] >= 0 else "right", va="center", fontsize=12, fontweight="bold",
                bbox={"facecolor": theme["band"] if yi >= y[6] else "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85})

    # Section labels, zero line and Dexter's WARP.
    ax.text(-4.95, y[0] - 0.85, "Official tests, beyond size", fontsize=11, color=theme["ink2"], va="center")
    ax.text(-4.95, y[6] - 0.9, "Movement-based metrics", fontsize=11, color=theme["ink2"], va="center")
    ax.axvline(0, color=theme["ink2"], linewidth=1, zorder=1)
    # Dashed blue line at WARP, the mean of the bars.
    ax.axvline(own["WARP"], color=theme["blue"], linewidth=2, linestyle=(0, (5, 3)), zorder=1)
    ax.text(own["WARP"], y[0] - 0.85, f"WARP {own['WARP']:+.2f}", ha="center", va="center", fontsize=13, fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.set_xlim(-3.15, 3.15)
    # Inverted y axis so the rows read top to bottom in list order.
    ax.set_ylim(y[-1] + 0.75, y[0] - 1.2)
    ax.set_yticks([])
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "+1", "+2", "+3"])

    # Save the figure and check WARP equals the component mean.
    save_writeup_figure(fig, "fig6_dexter_profile")
    logging.info(f"Profile mean {np.mean(values):.3f} vs WARP {own['WARP']:.3f}")


def create_score_figure(tables: dict) -> None:
    """Out-of-sample R² from the NGS score to WARP, each rung's gain in the darker blue, with the held-out-class result and rank ρ.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Ladder rows and the steps to show.
    theme = get_theme()
    rows = tables["ladder"].set_index("score")
    steps = [("NGS athleticism", "NGS athleticism score"), ("ABS", "ABS: official tests beyond size"), ("ABS-W (+ wave turn load)", "+ turn load"),
             ("ABS-W + braking", "+ braking"), ("WARP", "+ START inside, extra weight outside = WARP")]

    # Canvas and titles.
    fig = create_canvas((11, 4.9), "Pressure Prediction by Score, from NGS Athleticism to WARP",
                        "Bars: share of the player-to-player variance in pressure explained out of sample (R²). Right: rank correlation ρ. "
                        f"Same {rows.loc['WARP', 'n']:.0f} linemen",
                        "Bars: repeated 5-fold cross-validation. Dots: trained on two draft classes, scored on the third. "
                        "ρ: Spearman rank correlation with pressure, weight and draft class held fixed.")

    # Bar panel, with the rank ρ column to its right.
    ax = create_panel(fig, [4.35, 0.95, 5.3, 2.95])
    # The ρ column sits outside the axes, in figure coordinates. Each row's height maps the bar row (y from −0.5 to 4.8 over the
    # panel's 2.95 inches) to inches from the bottom of the figure.
    for i, (key, label) in enumerate(steps):
        last = i == len(steps) - 1
        fig.text(10.35 / 11, (0.95 + 2.95 * (4.8 - i) / 5.3) / 4.9, f"{rows.loc[key, 'rho']:.2f}", ha="center", va="center",
                 fontsize=15 if last else 12.5, fontweight="bold", color=theme["blue"] if last else theme["ink"])
    fig.text(10.35 / 11, (0.95 + 2.95 * 5.25 / 5.3) / 4.9, "Rank ρ", ha="center", va="center", fontsize=11, color=theme["ink2"])

    # Bars: each step's R² and its gain over the step before, with held-out R² dots.
    for i, (key, label) in enumerate(steps):
        value, held = rows.loc[key, "R2"], rows.loc[key, "heldOutR2"]
        # The first two rungs are single bars. Later rungs stack the gain (darker blue) on the previous rung's R².
        if i < 2:
            ax.barh(i, value, height=0.6, color=theme["context"] if i == 0 else theme["sky"])
        else:
            before = rows.loc[steps[i - 1][0], "R2"]
            ax.barh(i, before, height=0.6, color=theme["sky"])
            # The 0.002 offset leaves a thin seam between the base and the gain.
            ax.barh(i, value - before - 0.002, left=before + 0.002, height=0.6, color=theme["blue"])
        ax.scatter(held, i, s=62, color=theme["ink"], edgecolor="white", linewidth=1.5, zorder=4)
        last = i == len(steps) - 1
        ax.text(value + 0.008, i, f"{value:.2f}", va="center", fontsize=15 if last else 12.5, fontweight="bold")
        ax.text(-0.012, i, label, ha="right", va="center", fontsize=12, fontweight="bold" if last else "regular")

    # Label the unseen-class dot and finish the axes.
    ax.text(rows.loc["WARP", "heldOutR2"], 4.5, f"unseen class {rows.loc['WARP', 'heldOutR2']:.2f}", ha="center", va="center", fontsize=10.5, color=theme["ink2"])
    ax.axvline(0, color=theme["ink2"], linewidth=1)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(4.8, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])

    # Save the figure.
    save_writeup_figure(fig, "fig7_score_ladder")


def create_comparison_figure(tables: dict) -> None:
    """Side-by-side regressions of pressure vs expected on the NGS athleticism score and on WARP, same analysis sample.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Players, fit stats and the named risers and fallers.
    theme = get_theme()
    data = tables["cases"].copy()
    ladder = tables["ladder"].set_index("score")
    links = tables["links"][tables["links"]["check"] == "main"].set_index("score")
    # Name the two biggest fallers and risers from NGS to WARP among the players who moved toward their pressure rank.
    movers = data[data["towardPressure"]].sort_values("moveVsNGS")
    named = list(movers["display_name"].head(2)) + list(movers["display_name"].tail(2))
    named = [n for n in named if n != "Gervon Dexter"]

    # Panel settings: column, title, ladder key and colors.
    panels = [("ngs_athleticism_score", "NGS Athleticism Score", "NGS athleticism", theme["context"], theme["ink2"]),
              ("WARP", "WARP", "WARP", theme["blue"], theme["blue"])]

    # Canvas and titles.
    fig = create_canvas((11, 6.7), "Pressures Above Expected vs NGS Athleticism and WARP",
                        f"Each dot is one lineman: pressures per 100 rushes above expected, by score. Same {len(data)} linemen in both panels",
                        "ρ: Spearman rank correlation with pressure, weight and draft class held fixed. R²: out of sample, repeated 5-fold cross-validation.\n"
                        "Named: Dexter, plus the two biggest risers and fallers from NGS to WARP, all of whom moved toward their pressure rank.")

    # Each panel: standardized score vs pressure with an OLS fit and 95% band.
    for k, (column, title, key, dot, line) in enumerate(panels):
        ax = create_panel(fig, [0.85 + k * 5.15, 1.05, 4.6, 4.2], "y")
        # Standardize each score within the sample so both panels share one SD axis.
        x = (data[column] - data[column].mean()) / data[column].std()
        fit = sm.OLS(data["points"], sm.add_constant(x)).fit()
        grid = np.linspace(-3, 3, 100)
        # The band is the 95% confidence interval of the fitted mean, not a prediction interval for single players.
        band = fit.get_prediction(sm.add_constant(grid)).summary_frame(alpha=0.05)
        # The band is drawn in the panel's own hue, with dashed edges so its bounds read even where the fill is faint.
        ax.fill_between(grid, band["mean_ci_lower"], band["mean_ci_upper"], color=theme["sky"] if k else theme["context"], alpha=0.5,
                        linewidth=0, zorder=1)
        for edge in ["mean_ci_lower", "mean_ci_upper"]:
            ax.plot(grid, band[edge], color=line, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
        ax.plot(grid, band["mean"], color=line, linewidth=2.4, zorder=2)
        # A key in the empty lower-right corner says what the line, the band and its dashed bounds are.
        fill = Patch(facecolor=theme["sky"] if k else theme["context"], alpha=0.5, linewidth=0)
        bound = Line2D([], [], color=line, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.legend([Line2D([], [], color=line, linewidth=2.4), (fill, bound)], ["Least-squares fit", "95% confidence band (dashed: its bounds)"],
                  loc="lower right", frameon=False, fontsize=10, handlelength=2.4, borderaxespad=0.2)
        ax.axhline(0, color=theme["ink2"], linewidth=1, zorder=1)

        # Points: everyone, the named movers, then Dexter on top.
        own = data["nfl_id"] == tables["example"]
        label = data["display_name"].isin(named)
        ax.scatter(x[~own & ~label], data.loc[~own & ~label, "points"], s=52, color=dot, alpha=0.75 if k else 0.9, edgecolor="white", linewidth=1, zorder=3)
        ax.scatter(x[label], data.loc[label, "points"], s=70, color=theme["navy"], edgecolor="white", linewidth=1.2, zorder=4)
        ax.scatter(x[own], data.loc[own, "points"], s=150, color=theme["dexter"], edgecolor="white", linewidth=1.8, zorder=5)
        for i in data.index[label | own]:
            ax.annotate(data.loc[i, "display_name"], (x[i], data.loc[i, "points"]), xytext=(8, 7), textcoords="offset points", fontsize=10.5,
                        fontweight="bold" if own[i] else "medium", zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.8})

        # Axes, title and fit stats.
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-9, 8.5)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "+1", "+2", "+3"])
        ax.set_yticks([-8, -4, 0, 4, 8], ["−8", "−4", "0", "+4", "+8"] if k == 0 else [])
        ax.set_xlabel(f"{title} (SD)")
        ax.text(0, 1.035, title, fontsize=13.5, fontweight="bold", va="bottom", transform=ax.transAxes)
        ax.text(1, 1.035, f"ρ {links.loc[key, 'rho']:.2f}   R² {ladder.loc[key, 'R2']:.2f}", ha="right", va="bottom", fontsize=13.5,
                fontweight="bold", color=theme["blue"] if k else theme["ink"], transform=ax.transAxes)

    # Save the figure.
    save_writeup_figure(fig, "fig8_ngs_vs_warp")
    logging.info(f"Comparison figure: named {named}")


def create_fit_figure(tables: dict) -> None:
    """WARP's miss on every player against his rush count, over the misses chance alone would produce.

    Args:
        tables (dict): Output of get_writeup_tables.

    Returns:
        None
    """
    # Leave-one-out misses and the binomial chance range.
    theme = get_theme()
    data = find_fit_misses(tables)
    # The sample's raw pressure rate, pooled over all rushes.
    rate = np.average(data["rawPressureAll"], weights=data["repsAll"])
    # 196 = 1.96 × 100: the 95% binomial half-width in pressures per 100 rushes, traced over a log-spaced range of rush counts.
    reps = np.geomspace(45, 1250, 200)
    edge = 196 * np.sqrt(rate * (1 - rate) / reps)
    # A player is inside when the miss is no bigger than the half-width at that player's own rush count.
    inside = data["miss"].abs() <= 196 * np.sqrt(rate * (1 - rate) / data["repsAll"])

    # Canvas and titles.
    fig = create_canvas((11, 6.7), "WARP Prediction Error by Number of Pass Rushes",
                        "Actual minus WARP-predicted pressures per 100 rushes. Shaded: the range chance alone gives 95% of the time",
                        f"Each prediction leaves that player out. Chance range: binomial, at the sample's {rate:.1%} pressure rate. "
                        f"{inside.sum()} of {len(data)} players fall inside it.")

    # Chance band and zero line.
    ax = create_panel(fig, [0.95, 1.05, 9.6, 4.75], "y")
    # The context gray at low alpha keeps the band visible without hiding the gray player dots inside it. Dashed edges mark the bounds.
    ax.fill_between(reps, -edge, edge, color=theme["context"], alpha=0.55, linewidth=0, zorder=0)
    for sign in [1, -1]:
        ax.plot(reps, sign * edge, color=theme["ink2"], linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=theme["ink2"], linewidth=1, zorder=1)
    # Name each edge just outside the band, at rush counts where no player or label sits.
    for sign, start, va in [(1, 260, "bottom"), (-1, 480, "top")]:
        limit = 196 * np.sqrt(rate * (1 - rate) / start)
        ax.text(start, sign * (limit + 0.3), f"{'upper' if sign > 0 else 'lower'} 95% chance limit", ha="left", va=va, fontsize=10.5,
                color=theme["ink2"], fontweight="medium")

    # Hand-placed label offsets for the best- and worst-predicted players.
    best = {"YaYa Diaby": (50, 0), "Keeanu Benton": (0, -16), "Braden Fiske": (-50, 0), "Jalen Redmond": (0, 13)}
    worst = {"Jared Verse": (0, 14), "Byron Young": (-4, 14), "Darius Robinson": (0, -16), "Maason Smith": (-48, 0), "Cedric Johnson": (54, 0),
             "Brenton Cox": (-46, 0), "Javon Solomon": (-53, 0), "Adetomiwa Adebawore": (76, 0)}

    # Plot each player, colored as Dexter, best, worst or other.
    for i, row in data.iterrows():
        name = row["display_name"]
        own = row["nfl_id"] == tables["example"]
        color = theme["dexter"] if own else theme["blue"] if name in best else theme["navy"] if name in worst else theme["context"]
        ax.scatter(row["repsAll"], row["miss"], s=150 if own else 95 if name in best or name in worst else 48, color=color, edgecolor="white", linewidth=1.4,
                   zorder=5 if own else 4 if color != theme["context"] else 3)
        # Only Dexter and the hand-placed players get a name label.
        offset = (52, -12) if own else best.get(name, worst.get(name))
        if offset is not None:
            ax.annotate(name, (row["repsAll"], row["miss"]), xytext=offset, textcoords="offset points", ha="center", va="center", fontsize=11,
                        fontweight="bold" if own else "medium")

    # Axes on a log rep scale.
    ax.set_xscale("log")
    ax.set_xlim(47, 1250)
    ax.set_ylim(-7.3, 6.8)
    # Each rush-count tick also prints the chance limit at that count, so the band's width can be read off directly.
    ticks = [50, 100, 200, 400, 800]
    ax.set_xticks(ticks, [f"{n}\n±{196 * np.sqrt(rate * (1 - rate) / n):.1f}" for n in ticks])
    ax.minorticks_off()
    ax.set_yticks([-6, -3, 0, 3, 6], ["−6", "−3", "0", "+3", "+6"])
    ax.set_xlabel("Qualifying NFL pass rushes (log scale), with the 95% chance limit at each count")
    ax.text(49, 6.35, "Better than WARP expected", fontsize=10.5, color=theme["ink2"], va="center")
    ax.text(49, -6.9, "Worse than WARP expected", fontsize=10.5, color=theme["ink2"], va="center")

    # Save the figure and log the misses outside the chance range.
    save_writeup_figure(fig, "fig9_fit")
    outside = data.loc[~inside, ["display_name", "repsAll", "miss"]].round(1)
    logging.info(f"Fit: {inside.sum()} of {len(data)} inside the chance range; outside:\n{outside.to_string(index=False)}")

    # Export accuracy for rushers with more than 200 rushes.
    accuracy = find_large_sample_accuracy(tables, 200)
    wf.export_table(accuracy, "warp_large_sample_accuracy")
    logging.info(f"Rushers with more than 200 rushes:\n{accuracy.round(3).to_string(index=False)}")
