"""Player event labels, prior-event history, and future player fixtures."""

from functools import partial

import numpy as np
import pandas as pd

from app.ml.features import (
    FIRST_TRAINING_SEASON,
    PLAYER_POSITIONS,
    build_features,
    eligible_history,
    group_history,
    load_deadline_inputs,
)
from app.ml.scoring_rules import RARE_EVENT_POINTS
from app.ml.team_data import TEAM_ALIASES, upcoming_team_features
from app.ml_data.dataset import load_matches
from app.ml_data.schema import MATCH_COLUMNS, MATCH_KEY
from app.ml_data.sync_current import current_roster

COUNTS = ("goals_scored", "assists", "saves")
EVENTS = (*COUNTS, "bonus", "is_defcon")
HISTORY_WINDOW = 10
UPSTREAM_COLUMNS = (
    "p_play",
    "p_60",
    "minutes_if_short",
    "minutes_if_long",
    "team_expected_goals",
    "opponent_expected_goals",
)


def _event_history(group, *, include_rare=False):
    minutes = group["minutes"].to_numpy(dtype=float)
    eligible, ranks, _, _ = eligible_history(group, np.isfinite(minutes))
    window = (eligible & (ranks <= HISTORY_WINDOW) & (minutes > 0)).astype(float)
    form = {}
    count_events = (*COUNTS, *RARE_EVENT_POINTS) if include_rare else COUNTS
    for event in count_events:
        observed = group[event].notna().to_numpy()
        form[f"{event}_sum"] = window @ group[event].fillna(0).to_numpy(dtype=float)
        form[f"{event}_exposure"] = window @ np.where(observed, minutes / 90, 0)
    for event, classes in (("bonus", range(4)), ("is_defcon", range(2))):
        for value in classes:
            form[f"{event}_{value}_count"] = window @ group[event].eq(value).fillna(
                False
            ).to_numpy(dtype=float)
    return pd.DataFrame(form, index=group.index)


def build_event_rows(matches, deadlines, snapshots, *, as_of=None, include_rare=False):
    rows = build_features(matches, deadlines, snapshots, as_of=as_of)
    events = (*COUNTS, *RARE_EVENT_POINTS) if include_rare else COUNTS
    labels = matches[[*MATCH_KEY, *events, "bonus"]].copy()
    if include_rare:
        labels["yellow_cards"] = labels["yellow_cards"].mask(
            labels["red_cards"].gt(0), 0
        )
    rows = rows.loc[rows["position"].isin(PLAYER_POSITIONS)].merge(
        labels, on=MATCH_KEY, validate="one_to_one"
    )
    if rows.empty:
        return rows
    return rows.join(
        group_history(
            rows,
            ["season", "element"],
            partial(_event_history, include_rare=include_rare),
        )
    )


def load_event_rows(conn):
    matches = load_matches(conn, FIRST_TRAINING_SEASON)
    deadlines, snapshots = load_deadline_inputs(conn, FIRST_TRAINING_SEASON)
    return build_event_rows(matches, deadlines, snapshots)


def live_event_rows(conn, as_of, gw):
    """Build future player rows from the cached roster and open team fixtures."""
    teams, coverage = upcoming_team_features(conn, as_of, gw)
    season = teams["season"].iat[0]
    roster = current_roster(conn, season)
    history = load_matches(conn, FIRST_TRAINING_SEASON)
    deadlines, snapshots = load_deadline_inputs(conn, FIRST_TRAINING_SEASON)
    return (
        scheduled_event_rows(roster, history, teams, deadlines, snapshots, as_of),
        teams,
        coverage,
    )


def scheduled_event_rows(
    roster, history, teams, deadlines, snapshots, as_of, *, include_rare=False
):
    roster_cols = ["season", "element", "player_key", "position", "team_name", "is_manager"]
    if "now_cost" in roster.columns:
        roster_cols = [*roster_cols, "now_cost"]
    roster = roster.loc[~roster["is_manager"], roster_cols].copy()
    roster["team_name"] = roster["team_name"].replace(TEAM_ALIASES)
    season = teams["season"].iat[0]
    keys = [
        "season",
        "fixture",
        "gw",
        "kickoff_time",
        "team_name",
        "opponent_name",
        "was_home",
    ]
    targets = teams[keys].merge(
        roster, on=["season", "team_name"], validate="many_to_many"
    )
    if targets[keys].drop_duplicates().shape[0] != len(teams):
        raise ValueError("Current roster is missing at least one scheduled team")
    if "now_cost" in targets.columns:
        targets["value"] = targets["now_cost"]
    history = history.loc[
        ~(history["season"].eq(season) & history["fixture"].isin(targets["fixture"]))
    ].copy()
    for column in ("team_name", "opponent_name"):
        history[column] = history[column].replace(TEAM_ALIASES)
    new_rows = targets.reindex(columns=[*MATCH_COLUMNS, "player_key"])
    matches = pd.concat([history, new_rows], ignore_index=True)
    features = build_event_rows(
        matches, deadlines, snapshots, as_of=as_of, include_rare=include_rare
    )
    return features.loc[
        features["season"].eq(season) & features["fixture"].isin(targets["fixture"])
    ]
