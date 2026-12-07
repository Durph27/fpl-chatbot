"""Canonical fixture scores and pre-deadline team form from MySQL."""

from functools import partial

import pandas as pd
from sqlalchemy import text

from app.ml.features import (
    FIRST_TRAINING_SEASON,
    RESULT_DELAY,
    WINDOWS,
    group_history,
    load_deadline_inputs,
    team_history,
    week_cutoffs,
)
from app.ml_data.schema import database_deadline, season_for_deadline

FIXTURE_KEY = ["season", "fixture"]
FIXTURE_CONTEXT = [*FIXTURE_KEY, "gw", "kickoff_time"]
SCORE_COLUMNS = ["team_h_score", "team_a_score"]
TEAM_COLUMNS = ["home_team", "away_team"]
TEAM_STATS = ("goals_for", "goals_against")
TEAM_ALIASES = {"Ipswich Town": "Ipswich"}
FORM_COLUMNS = [
    f"{stat}_{window}"
    for window in WINDOWS
    for stat in ("goals_for", "goals_against", "prior_matches")
]


def collapse_fixture_scores(rows):
    """Require two reciprocal sides and one consistent result for each fixture."""
    sides = rows[
        [*FIXTURE_CONTEXT, *SCORE_COLUMNS, "was_home", "team_name", "opponent_name"]
    ]
    sides = sides.drop_duplicates()
    scores = sides[SCORE_COLUMNS]
    if sides.isna().any().any() or not (scores.ge(0) & scores.mod(1).eq(0)).all().all():
        raise ValueError(
            "Archived fixtures require complete context and integer scores"
        )
    if (
        not sides["was_home"].isin([0, 1]).all()
        or sides.duplicated([*FIXTURE_KEY, "was_home"]).any()
    ):
        raise ValueError("Conflicting data for an archived fixture side")
    home = sides.loc[sides["was_home"].astype(bool)]
    away = sides.loc[~sides["was_home"].astype(bool)]
    shared = [*FIXTURE_CONTEXT, *SCORE_COLUMNS]
    fixtures = home.merge(
        away,
        left_on=[*shared, "team_name", "opponent_name"],
        right_on=[*shared, "opponent_name", "team_name"],
        validate="one_to_one",
    )
    if (
        len(fixtures) * 2 != len(sides)
        or fixtures["team_name_x"].eq(fixtures["opponent_name_x"]).any()
    ):
        raise ValueError(
            "Archived fixture sides disagree on teams, kickoff, gameweek or score"
        )
    return fixtures[[*shared, "team_name_x", "opponent_name_x"]].rename(
        columns={"team_name_x": "home_team", "opponent_name_x": "away_team"}
    )


def _newly_promoted_flags(sides, previous_clubs=None):
    clubs_by_season = sides.groupby("season")["team_name"].agg(set).to_dict()
    seasons = sorted(clubs_by_season)
    prior_map = {}
    for idx, season in enumerate(seasons):
        if idx > 0:
            prior_map[season] = clubs_by_season[seasons[idx - 1]]
        elif previous_clubs is not None:
            prior_map[season] = set(previous_clubs)
    team_promoted = pd.Series(0.0, index=sides.index)
    opp_promoted = pd.Series(0.0, index=sides.index)
    for season, prior in prior_map.items():
        mask = sides["season"].eq(season)
        team_promoted.loc[mask] = (~sides.loc[mask, "team_name"].isin(prior)).astype(float)
        opp_promoted.loc[mask] = (~sides.loc[mask, "opponent_name"].isin(prior)).astype(float)
    return team_promoted, opp_promoted


def build_team_features(
    fixtures, deadlines=None, snapshots=None, *, as_of=None, previous_clubs=None
):
    """Represent each team in a fixture once and attach eligible form on both sides."""
    if fixtures.empty or fixtures.duplicated(FIXTURE_KEY).any():
        raise ValueError("Expected a non-empty table of unique season-fixture rows")
    fixtures = fixtures.copy()
    fixtures["kickoff_time"] = pd.to_datetime(
        fixtures["kickoff_time"], utc=True
    ).dt.tz_convert(None)
    fixtures[TEAM_COLUMNS] = fixtures[TEAM_COLUMNS].replace(TEAM_ALIASES)
    cutoffs = week_cutoffs(fixtures, deadlines, snapshots)
    if as_of is not None:
        cutoffs["feature_cutoff"] = cutoffs["feature_cutoff"].clip(upper=as_of)
    fixtures = fixtures.merge(cutoffs, on=["season", "gw"], validate="many_to_one")
    context = fixtures[[*FIXTURE_CONTEXT, "feature_cutoff", "deadline_source"]]
    sides = pd.concat(
        [
            context.assign(
                team_name=fixtures["home_team"],
                opponent_name=fixtures["away_team"],
                was_home=True,
                goals_for=fixtures["team_h_score"],
                goals_against=fixtures["team_a_score"],
            ),
            context.assign(
                team_name=fixtures["away_team"],
                opponent_name=fixtures["home_team"],
                was_home=False,
                goals_for=fixtures["team_a_score"],
                goals_against=fixtures["team_h_score"],
            ),
        ],
        ignore_index=True,
    )
    team_promoted, opp_promoted = _newly_promoted_flags(sides, previous_clubs)
    sides["team_newly_promoted"] = team_promoted
    sides["opponent_newly_promoted"] = opp_promoted
    history = group_history(
        sides,
        ["season", "team_name"],
        partial(team_history, stats=TEAM_STATS, require_score=True),
    )
    sides = sides.join(history[FORM_COLUMNS])
    opponent_history = sides[[*FIXTURE_KEY, "team_name", *FORM_COLUMNS]].rename(
        columns={
            "team_name": "opponent_name",
            **{name: f"opponent_{name}" for name in FORM_COLUMNS},
        }
    )
    return (
        sides.merge(
            opponent_history, on=[*FIXTURE_KEY, "opponent_name"], validate="one_to_one"
        )
        .sort_values([*FIXTURE_KEY, "was_home"], ascending=[True, True, False])
        .reset_index(drop=True)
    )


def load_fixture_archive(conn):
    """Read distinct fixture sides and the deadline sources shared with player features."""
    sides = pd.read_sql(
        text("""
        SELECT DISTINCT season, fixture, gw, kickoff_time, team_h_score, team_a_score,
                        was_home, team_name, opponent_name
        FROM match_stats
        WHERE season >= :first_season AND NOT is_manager
    """),
        conn,
        params={"first_season": FIRST_TRAINING_SEASON},
    )
    return collapse_fixture_scores(sides), *load_deadline_inputs(
        conn, FIRST_TRAINING_SEASON
    )


def load_cached_schedule(conn, season):
    """Read the FPL fixture cache, including unassigned and undated fixtures."""
    schedule = pd.read_sql(
        text("""
        SELECT f.id AS fixture, f.event AS gw, f.kickoff_time, e.deadline_time, f.finished,
               h.name AS home_team, a.name AS away_team
        FROM fixtures f LEFT JOIN events e ON e.id = f.event
        JOIN teams h ON h.id = f.team_h JOIN teams a ON a.id = f.team_a
    """),
        conn,
    ).assign(season=season)
    for column in ("kickoff_time", "deadline_time"):
        schedule[column] = pd.to_datetime(schedule[column], utc=True).dt.tz_convert(
            None
        )
    schedule[TEAM_COLUMNS] = schedule[TEAM_COLUMNS].replace(TEAM_ALIASES)
    return schedule


def forecastable_fixtures(schedule, as_of):
    return schedule.loc[
        schedule["deadline_time"].gt(as_of)
        & schedule["kickoff_time"].gt(as_of)
        & schedule["kickoff_time"].gt(schedule["deadline_time"])
    ]


def upcoming_team_features(conn, as_of, gw=None):
    """Return fixtures for an open Gameweek from the cached FPL schedule."""
    season_start = database_deadline(conn)
    if season_start is None:
        raise ValueError("Load the current FPL Gameweek schedule before predicting")
    season = season_for_deadline(season_start)
    archive, deadlines, snapshots = load_fixture_archive(conn)
    schedule = load_cached_schedule(conn, season)
    future = forecastable_fixtures(schedule, as_of)
    if gw is None and not future.empty:
        gw = int(future.sort_values(["deadline_time", "gw"]).iloc[0]["gw"])
    targets = future.loc[future["gw"].eq(gw)]
    if targets.empty:
        raise ValueError(
            "No fixtures with a future Gameweek deadline in the cached schedule"
        )

    current_archive = archive.loc[archive["season"].eq(season)]
    prior_seasons = sorted(s for s in archive["season"].unique() if s < season)
    previous_clubs = (
        set(archive.loc[archive["season"].eq(prior_seasons[-1]), "home_team"])
        | set(archive.loc[archive["season"].eq(prior_seasons[-1]), "away_team"])
        if prior_seasons
        else None
    )
    return (
        future_team_rows(
            current_archive, targets, deadlines, snapshots, as_of, previous_clubs=previous_clubs
        ),
        forecast_coverage(current_archive, schedule, as_of),
    )


def forecast_coverage(current_archive, schedule, as_of):
    known = current_archive.loc[current_archive["kickoff_time"] + RESULT_DELAY < as_of]
    elapsed = schedule.loc[schedule["kickoff_time"] + RESULT_DELAY < as_of]
    missing_results = int((~elapsed["fixture"].isin(known["fixture"])).sum())
    return {
        "archive_last_gw": int(known["gw"].max()) if not known.empty else None,
        "elapsed_fixtures_missing_results": missing_results,
    }


def future_team_rows(
    current_archive, targets, deadlines, snapshots, as_of, *, previous_clubs=None
):
    history = current_archive.loc[~current_archive["fixture"].isin(targets["fixture"])]
    fixtures = pd.concat(
        [
            history,
            targets[[*FIXTURE_CONTEXT, *TEAM_COLUMNS]].assign(
                team_h_score=float("nan"), team_a_score=float("nan")
            ),
        ],
        ignore_index=True,
    )
    rows = build_team_features(
        fixtures, deadlines, snapshots, as_of=as_of, previous_clubs=previous_clubs
    )
    return rows.loc[rows["fixture"].isin(targets["fixture"])]
