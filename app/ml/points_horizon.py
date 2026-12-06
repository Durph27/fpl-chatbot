"""Plan a fixed-as-of fixture horizon and aggregate expected points by Gameweek."""

import numpy as np
import pandas as pd

from app.ml.features import SNAPSHOT_COLUMNS, adjust_xpts_for_availability
from app.ml.scoring_rules import COMPONENTS
from app.ml.team_data import TEAM_ALIASES, TEAM_COLUMNS, forecastable_fixtures

WEEK_PLAYER_KEY = ["season", "gw", "element"]
WEEK_TOTALS = [*COMPONENTS, "xpts_raw"]
PLAYER_KEY = ["season", "element"]


def plan_gameweeks(schedule, deadlines, as_of, horizon, start_gw=None):
    upcoming = deadlines.loc[deadlines["deadline_time"].gt(as_of)]
    if start_gw is None and not upcoming.empty:
        start_gw = int(upcoming.sort_values(["deadline_time", "gw"])["gw"].iat[0])
    if not upcoming["gw"].eq(start_gw).any():
        raise ValueError("The starting Gameweek must have an open deadline in MySQL")
    gameweeks = pd.Index(
        range(start_gw, min(start_gw + horizon, int(deadlines["gw"].max()) + 1)),
        name="gw",
    )
    weeks = upcoming.set_index("gw").reindex(gameweeks).reset_index()
    scheduled = schedule.loc[schedule["gw"].isin(gameweeks)]
    targets = forecastable_fixtures(
        scheduled.loc[~scheduled["finished"].eq(True)], as_of
    )
    pending = scheduled.loc[~scheduled["fixture"].isin(targets["fixture"])]
    unassigned = schedule.loc[schedule["gw"].isna() & ~schedule["finished"].eq(True)]
    return weeks, targets, pending, unassigned


def _schedule_counts(fixtures, keys, name):
    return (
        pd.concat(
            [
                fixtures[[*keys, side]].rename(columns={side: "team_name"})
                for side in TEAM_COLUMNS
            ],
            ignore_index=True,
        )
        .groupby([*keys, "team_name"], as_index=False)
        .size()
        .rename(columns={"size": name})
    )


def aggregate_gameweeks(
    roster, weeks, fixtures, player_context, schedule, pending, unassigned
):
    roster = roster.loc[
        ~roster["is_manager"], [*PLAYER_KEY, "team_name", "position"]
    ].copy()
    roster["team_name"] = roster["team_name"].replace(TEAM_ALIASES)
    catalog_complete = (
        len(schedule)
        == roster["team_name"].nunique() * (roster["team_name"].nunique() - 1)
        and set(roster["team_name"])
        == set(schedule["home_team"])
        == set(schedule["away_team"])
        and not schedule.duplicated(TEAM_COLUMNS).any()
    )
    result = roster.merge(weeks, how="cross")
    result = result.merge(
        _schedule_counts(pending, ["gw"], "pending_fixtures"),
        on=["gw", "team_name"],
        how="left",
    )
    result = result.merge(
        _schedule_counts(unassigned, [], "unassigned_fixtures"),
        on="team_name",
        how="left",
    )
    if fixtures.empty:
        totals = pd.DataFrame(columns=[*WEEK_PLAYER_KEY, *WEEK_TOTALS, "fixture_count"])
        snapshots = pd.DataFrame(columns=[*WEEK_PLAYER_KEY, *SNAPSHOT_COLUMNS])
    else:
        grouped = fixtures.groupby(WEEK_PLAYER_KEY, as_index=True)
        totals = (
            grouped[WEEK_TOTALS]
            .sum()
            .assign(fixture_count=grouped.size())
            .reset_index()
        )
        snapshots = player_context[
            [*WEEK_PLAYER_KEY, *SNAPSHOT_COLUMNS]
        ].drop_duplicates()
    result = result.merge(totals, on=WEEK_PLAYER_KEY, how="left", validate="one_to_one")
    result = result.merge(
        snapshots, on=WEEK_PLAYER_KEY, how="left", validate="one_to_one"
    )
    for column in ("fixture_count", "pending_fixtures", "unassigned_fixtures"):
        result[column] = result[column].fillna(0).astype(int)
    uncertain = (
        result["pending_fixtures"].gt(0)
        | result["unassigned_fixtures"].gt(0)
        | result["deadline_time"].isna()
        | (not catalog_complete)
    )
    has_fixture = result["fixture_count"].gt(0)
    result["schedule_status"] = np.select(
        [has_fixture & uncertain, has_fixture, uncertain],
        ["partial", "scheduled", "unresolved"],
        default="blank",
    )
    result.loc[result["schedule_status"].eq("blank"), WEEK_TOTALS] = 0.0
    result["availability_factor"] = adjust_xpts_for_availability(
        pd.Series(1.0, index=result.index), result
    )
    result["xpts_adjusted"] = result["xpts_raw"] * result["availability_factor"]
    return result.sort_values(["gw", "element"]).reset_index(
        drop=True
    ), catalog_complete


def horizon_totals(weekly, horizon):
    """Return sums of the forecastable fixtures and coverage for each requested span."""
    result = (
        weekly[[*PLAYER_KEY, "position", "team_name"]]
        .drop_duplicates()
        .set_index(PLAYER_KEY)
    )
    first_gw = weekly["gw"].min()
    for size in (1, 5, 8):
        if size > horizon:
            continue
        rows = weekly.loc[weekly["gw"].lt(first_gw + size)].copy()
        rows["known_week"] = rows["schedule_status"].isin(("scheduled", "blank"))
        groups = rows.groupby(PLAYER_KEY)
        result[f"xpts_raw_{size}gw"] = groups["xpts_raw"].sum(min_count=1)
        result[f"xpts_{size}gw"] = groups["xpts_adjusted"].sum(min_count=1)
        result[f"fixtures_{size}gw"] = groups["fixture_count"].sum()
        result[f"complete_{size}gw"] = groups["known_week"].sum().eq(size)
    return result.reset_index()
