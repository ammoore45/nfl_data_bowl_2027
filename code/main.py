import logging
import os

import pandas as pd
from dotenv import load_dotenv

import warp_functions as wf
import writeup_figure_functions as wff

pd.options.mode.chained_assignment = None


def main() -> None:
    """WARP: Combine athleticism → NFL pass-rush pressure.

    Stages:
        1. DL players, pass-rush reps (REG + POST; unblocked pressures and
           quick throws dropped) and expected-pressure rates. Game tracking
           supplies each rep's reaction band and dropback end.
        2. Athleticism Beyond Size (ABS), its reliability, and specificity:
           ABS against every position group's efficiency outcomes.
        3. Combine tracking inputs: the onset-free forty start, wave turn
           load and normalized braking.
        4. Weight-Adjusted Rush Potential (WARP): the
           score ladder vs NGS, rank movers and (RUN_SCORE_VALIDATION) the
           honest nested validation and braking sensitivity.
        5. Writeup figures: the nine figures (two animated), drawn from the
           exported tables and saved to WRITEUP_FIGURE_DIR.

    Only the tables the writeup uses are exported.

    Args:
        None

    Returns:
        None
    """
    # Load settings from .env and start logging.
    load_dotenv(wf.get_root_dir() / ".env")
    wf.create_logger()
    bootstraps = int(os.getenv("BOOTSTRAPS"))
    seed = int(os.getenv("SEED"))
    min_tests = int(os.getenv("MIN_TESTS"))
    ladder_repeats = int(os.getenv("LADDER_REPEATS"))
    nested_repeats = int(os.getenv("NESTED_REPEATS"))
    run_validation = os.getenv("RUN_SCORE_VALIDATION") == "True"

    # Stage 1: DL players, pass-rush reps and expected-pressure rates.
    dl = wf.get_dl_players()
    reps = wf.get_rush_reps(dl["nfl_id"])
    rush_roles = wf.create_rush_role_table(reps)

    # Game tracking: reaction time and dropback end for each rep.
    rush_frames = wf.get_rush_frames(reps)
    reaction = wf.find_reaction_times(rush_frames, reps)
    ends = wf.find_dropback_ends(rush_frames, reps)
    del rush_frames

    # Create expected pressure rates and merge back onto Players frame
    reps = wf.create_reaction_adjustment(reps, reaction)
    reps = wf.create_dropback_filter(reps, ends)
    reps = wf.get_focus_reps(reps)
    rates = wf.create_pressure_rates(reps)
    dl = dl.merge(rates, on="nfl_id", how="left")
    dl = dl.merge(rush_roles, on="nfl_id", how="left")
    wf.export_table(reps, "rush_reps")

    # Stage 2: ABS, its reliability and specificity.
    components = wf.get_sheet_components()
    sheet_scores = wf.create_component_scores(dl, components)
    dl["sheetComposite"] = wf.create_composite_from_scores(
        sheet_scores, min_tests
    )

    # Reliability and power.
    reliability = wf.find_reliability_table(dl, reps, sheet_scores)
    wf.export_logged_table(
        reliability, "reliability", "Reliability and power"
    )

    # Specificity: ABS against every position group's outcomes.
    plays = wf.get_all_player_play()
    outcomes = wf.create_position_outcomes(plays)
    del plays
    specificity = wf.find_specificity_table(outcomes)
    wf.export_logged_table(specificity, "specificity", "Specificity")

    # Stage 3: Combine tracking inputs.
    combine_frames = wf.get_combine_frames(dl["nfl_id"])
    attempts = wf.create_attempt_table(combine_frames)
    wf.export_table(attempts, "combine_attempts")

    # Merge the tracked 10-yard time and wave turn load.
    tracked = wf.create_player_tracking(attempts)
    wave = f"{wf.get_wave_drill()}__turnLoad"
    tracked = tracked[["nfl_id", "trackTen", wave]]
    dl = dl.merge(tracked, on="nfl_id", how="left")

    # Merge the forty start and braking inputs.
    score_inputs = wf.create_score_inputs(combine_frames)
    dl = dl.merge(score_inputs, on="nfl_id", how="left")

    # Stage 4: WARP
    parts = wf.create_score_parts(dl, wave, sheet_scores)

    # Score ladder: every rung against NGS.
    ladder_specs = wf.get_ladder_specs()
    for label, (_, spec) in ladder_specs.items():
        dl[label] = wf.create_score_variant(parts, *spec)
    ladder = wf.find_score_ladder_table(
        dl, ladder_repeats, bootstraps, seed
    )
    wf.export_logged_table(
        ladder, "warp_ladder", "WARP ladder and decomposition"
    )

    # Descriptive links.
    warp_links = wf.find_warp_link_table(dl)
    wf.export_logged_table(
        warp_links, "warp_links", "WARP links (descriptive)"
    )

    # Rank movers vs NGS.
    cases = wf.find_case_table(dl, parts)
    wf.export_table(cases, "warp_cases")
    movers = cases[cases["moveVsNGS"].abs() >= 15]
    toward_share = movers["towardPressure"].mean()
    logging.info(
        f"WARP vs NGS: {len(movers)} players move ≥ 15 ranks, "
        f"{toward_share:.0%} toward their pressure rank"
    )

    # Component scores.
    component_table = wf.create_component_table(dl, parts)
    wf.export_table(component_table, "warp_components")

    # Nested validation and braking sensitivity (optional).
    if run_validation:
        menu = wf.create_score_menu(parts)
        nested, nested_picks = wf.find_nested_score_tables(
            dl, menu, nested_repeats, bootstraps, seed
        )
        wf.export_logged_table(
            nested, "warp_nested", "WARP nested validation"
        )
        wf.export_table(nested_picks, "warp_nested_picks")
        top_picks = nested_picks.groupby("evaluation").head(3)
        logging.info(
            f"Most-picked variants:\n{top_picks.to_string(index=False)}"
        )
        sensitivity = wf.find_score_sensitivity_table(
            dl, combine_frames, parts, ladder_repeats, bootstraps, seed
        )
        wf.export_logged_table(
            sensitivity, "warp_sensitivity", "WARP sensitivity"
        )

    # Export the DL table.
    wf.export_table(dl, "dl_players")

    # Stage 5: writeup figures, drawn from the exported tables.
    # The figures re-read the CSVs written above, so they match the
    # writeup tables exactly. Fonts are registered once before any drawing.
    wff.update_fonts()
    tables = wff.get_writeup_tables()

    # Fig 1: the NGS athleticism score against every position group's
    # per-play outcomes, the motivation for a pass-rush score.
    wff.create_motivation_figure(tables)

    # Fig 2: Dexter against the drafted DL of the same class.
    wff.create_hook_figure(tables)

    # Fig 3: Dexter's expected-pressure matrix, expected → actual by situation.
    wff.create_matrix_figure(tables)

    # Figs 4 and 5 replay Combine drill frames, so they need the tracking
    # held in memory since Stage 3. Each saves a GIF and a still PNG.
    wff.create_turn_load_figures(tables, combine_frames)
    wff.create_braking_figures(tables, combine_frames)

    # Fig 6: Dexter's WARP components, averaging to the score.
    wff.create_profile_figure(tables)

    # Fig 7: the score ladder from the NGS score to WARP.
    wff.create_score_figure(tables)

    # Fig 8: NGS and WARP against pressure on the same players.
    wff.create_comparison_figure(tables)

    # Fig 9: leave-one-out misses vs the chance range. It also exports the
    # large-sample accuracy table the writeup quotes.
    wff.create_fit_figure(tables)

    # Free the Combine tracking, which no stage needs after the figures.
    del combine_frames
    logging.info("WARP pipeline finished")


if __name__ == "__main__":
    main()
