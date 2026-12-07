"""Combine pre-deadline player and team forecasts into fixture-level xPts."""

import numpy as np
import pandas as pd

from app.ml.event_context import before_cutoff
from app.ml.features import DEFCON_POINTS, DEFCON_THRESHOLDS, FIRST_DEFCON_SEASON
from app.ml.scoring_rules import (
    CLEAN_SHEET_POINTS,
    COMPONENTS,
    DEFENSIVE_POSITIONS,
    RARE_EVENT_POINTS,
    goal_weights,
)
from app.ml_data.schema import MATCH_KEY

SCORING_VERSION = "xpts-v1"
RARE_PRIOR_EXPOSURE = 10


def rare_event_rates(rows, history):
    """Blend the player's last ten fixture rates with pre-cutoff position rates."""
    previous = before_cutoff(history, rows["feature_cutoff"].min())
    previous = previous.loc[previous["minutes"].gt(0)]
    rates = {}
    for event in RARE_EVENT_POINTS:
        observed = previous.loc[previous[event].notna()]
        if event == "penalties_saved":
            observed = observed.loc[observed["position"].eq("GK")]
        exposure = observed["minutes"] / 90
        overall = observed[event].sum() / exposure.sum() if len(observed) else 0.0
        by_position = (
            observed.assign(exposure=exposure)
            .groupby("position")[[event, "exposure"]]
            .sum()
        )
        prior = (
            rows["position"]
            .map(by_position[event] / by_position["exposure"])
            .fillna(overall)
        )
        rates[event] = (rows[f"{event}_sum"] + RARE_PRIOR_EXPOSURE * prior) / (
            rows[f"{event}_exposure"] + RARE_PRIOR_EXPOSURE
        )
    return pd.DataFrame(rates, index=rows.index)


def _conceded_pairs(mean):
    # For a Poisson count N, floor(N / 2) = (N - 1[N is odd]) / 2.
    return (mean + np.expm1(-2 * mean) / 2) / 2


def project_fixture_points(rows, events, rates):
    """Convert event forecasts to FPL points without applying availability."""
    if (
        rows.duplicated(MATCH_KEY).any()
        or not rows.index.is_unique
        or not rows[MATCH_KEY].equals(events[MATCH_KEY])
        or not rows.index.equals(rates.index)
    ):
        raise ValueError("Fixture features, event predictions and rates must align")
    p_play, p_long = events["p_play"], events["p_60"]
    p_short = p_play - p_long
    short = rows["minutes_if_short"] / 90
    long = rows["minutes_if_long"] / 90
    exposure = p_short * short + p_long * long
    opponent = rows["opponent_expected_goals"]
    short_goals, long_goals = opponent * short, opponent * long
    red_short = -np.expm1(-rates["red_cards"] * short)
    red_long = -np.expm1(-rates["red_cards"] * long)
    position = rows["position"]
    defenders = position.isin(DEFENSIVE_POSITIONS)
    defcon = rows["season"].ge(FIRST_DEFCON_SEASON) & position.isin(DEFCON_THRESHOLDS)
    clean_sheet_probability = p_long * (
        (1 - red_long) * np.exp(-long_goals) + red_long * np.exp(-opponent)
    )
    conceded = (
        p_short * (1 - red_short) * _conceded_pairs(short_goals)
        + p_long * (1 - red_long) * _conceded_pairs(long_goals)
        + (p_short * red_short + p_long * red_long) * _conceded_pairs(opponent)
    )
    result = rows[[*MATCH_KEY, "gw", "position"]].assign(
        appearance_points=p_play + p_long,
        goal_points=goal_weights(rows) * events["expected_goals"],
        assist_points=3 * events["expected_fpl_assists"],
        clean_sheet_points=position.map(CLEAN_SHEET_POINTS) * clean_sheet_probability,
        conceded_points=-conceded.where(defenders, 0),
        save_points=events["expected_save_points"].where(position.eq("GK"), 0),
        bonus_points=events["expected_bonus"],
        defcon_points=(DEFCON_POINTS * events["p_defcon"]).where(defcon, 0),
    )
    for event, points in RARE_EVENT_POINTS.items():
        result[f"{event}_points"] = points * exposure * rates[event]
    result["red_cards_points"] = RARE_EVENT_POINTS["red_cards"] * (
        p_short * red_short + p_long * red_long
    )
    result["penalties_saved_points"] = result["penalties_saved_points"].where(
        position.eq("GK"), 0
    )
    components = result[list(COMPONENTS)]
    if not np.isfinite(components.to_numpy(dtype=float)).all():
        raise ValueError("Fixture point components must be finite")
    return result.assign(xpts_raw=components.sum(axis=1))
