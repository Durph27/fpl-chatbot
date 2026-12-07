"""Fantasy Premier League scoring for archived player fixtures."""

import pandas as pd

from app.ml.features import DEFCON_POINTS, DEFCON_THRESHOLDS, FIRST_DEFCON_SEASON

GOAL_POINTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
CLEAN_SHEET_POINTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
DEFENSIVE_POSITIONS = ("GK", "DEF")
RARE_EVENT_POINTS = {
    "yellow_cards": -1,
    "red_cards": -3,
    "own_goals": -2,
    "penalties_saved": 5,
    "penalties_missed": -2,
}
COMPONENTS = (
    "appearance_points",
    "goal_points",
    "assist_points",
    "clean_sheet_points",
    "conceded_points",
    "save_points",
    "bonus_points",
    "defcon_points",
    *(f"{event}_points" for event in RARE_EVENT_POINTS),
)


def goal_weights(rows):
    position = rows["position"].replace({"GKP": "GK"})
    result = position.map(GOAL_POINTS)
    if result.isna().any():
        raise ValueError("Scoring requires a known FPL player position")
    return result.mask(position.eq("GK") & rows["season"].lt("2024-25"), 6)


def actual_components(rows):
    """Reconstruct actual points from FPL's recorded events and position."""
    position = rows["position"].replace({"GKP": "GK"})
    threshold = position.map(DEFCON_THRESHOLDS)
    defcon_eligible = rows["season"].ge(FIRST_DEFCON_SEASON) & threshold.notna()
    contribution = rows["defensive_contribution"]
    defcon = contribution.ge(threshold).astype(float).where(contribution.notna())
    minutes = rows["minutes"]
    components = pd.DataFrame(
        {
            "appearance_points": (minutes.gt(0).astype(int) + minutes.ge(60)).where(
                minutes.notna()
            ),
            "goal_points": rows["goals_scored"] * goal_weights(rows),
            "assist_points": 3 * rows["assists"],
            "clean_sheet_points": (
                rows["clean_sheets"] * position.map(CLEAN_SHEET_POINTS)
            ).where(position.ne("FWD"), 0),
            "conceded_points": -(rows["goals_conceded"] // 2).where(
                position.isin(DEFENSIVE_POSITIONS), 0
            ),
            "save_points": (rows["saves"] // 3).where(position.eq("GK"), 0),
            "bonus_points": rows["bonus"],
            "defcon_points": (DEFCON_POINTS * defcon).where(defcon_eligible, 0),
            **{
                f"{event}_points": rows[event] * points
                for event, points in RARE_EVENT_POINTS.items()
            },
        },
        index=rows.index,
    )
    # FPL's red-card deduction includes any yellow-card deduction.
    components["yellow_cards_points"] = components["yellow_cards_points"].where(
        rows["red_cards"].eq(0), 0
    )
    return components
