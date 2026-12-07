"""Copy the current MySQL roster and completed FPL fixtures into the ML archive."""

import pandas as pd
from sqlalchemy import inspect, text

from app.dbutil import upsert
from app.ml_data.players import write_players
from app.ml_data.schema import (
    MATCH_COLUMNS,
    database_deadline,
    metadata,
    season_for_deadline,
    season_lock,
)


def set_current_season(conn, deadline):
    season = season_for_deadline(deadline)
    conn.execute(
        text("UPDATE seasons SET is_current = FALSE WHERE is_current AND season <> :s"),
        {"s": season},
    )
    upsert(
        pd.DataFrame(
            [{"season": season, "is_current": True, "gw1_deadline": deadline}]
        ),
        "seasons",
        conn,
    )
    return season


def current_roster(conn, season):
    roster = pd.read_sql(
        "SELECT p.*, t.name AS team_name FROM players p JOIN teams t ON p.team = t.id",
        conn,
    )
    roster["season"] = season
    roster["element"] = roster["id"]
    roster["display_name"] = (
        roster["first_name"] + " " + roster["second_name"]
    ).str.strip()
    temp = roster.get(
        "has_temporary_code", pd.Series(False, index=roster.index)
    ).fillna(False)
    roster["fpl_code"] = (
        roster["code"].where(roster["code"].gt(0) & ~temp.astype(bool)).astype("Int64")
    )
    roster["player_key"] = [
        f"code:{code}" if pd.notna(code) else f"element:{season}:{element}"
        for element, code in zip(roster["element"], roster["fpl_code"])
    ]
    roster["is_manager"] = roster["element_type"].eq(5)
    roster["position"] = roster["position"].mask(roster["is_manager"], "MID")
    roster["source"] = "api"
    return roster


def write_current(conn, *, require_complete=False):
    deadline = database_deadline(conn)
    if deadline is None:
        raise RuntimeError(
            "Run python -m app.ingest to load the current FPL season first."
        )
    season = set_current_season(conn, deadline)
    roster = current_roster(conn, season)
    write_players(conn, roster)

    if not inspect(conn).has_table("player_history"):
        if require_complete:
            raise ValueError("Player history was not loaded")
        print(f"{season}: roster archived, no player_history table yet")
        return season
    rows = pd.read_sql(
        """
        SELECT h.*, f.event AS fixture_gw,
               IF(h.was_home, f.team_a, f.team_h) AS fixture_opponent,
               IF(h.was_home, home.name, away.name) AS team_name,
               IF(h.was_home, away.name, home.name) AS opponent_name
        FROM player_history h
        JOIN fixtures f ON f.id = h.fixture
        JOIN teams home ON home.id = f.team_h
        JOIN teams away ON away.id = f.team_a
        WHERE f.finished = TRUE
        """,
        conn,
    )
    if require_complete:
        finished = set(
            conn.execute(text("SELECT id FROM fixtures WHERE finished = TRUE")).scalars()
        )
        sides = rows.groupby("fixture")["was_home"].nunique()
        missing = finished.difference(sides.index[sides.eq(2)])
        if missing:
            raise ValueError(
                f"Finished fixtures require history from both teams: {sorted(missing)}"
            )
    if not rows["opponent_team"].eq(rows["fixture_opponent"]).all():
        raise ValueError("player_history opponent does not match the season's fixture")
    if not rows["round"].eq(rows["fixture_gw"]).all():
        raise ValueError(
            "player_history gameweek does not match its fixture. Refresh history."
        )
    if (
        rows[
            ["kickoff_time", "total_points", "minutes", "team_h_score", "team_a_score"]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError(
            "A completed player_history row is missing its date, labels or scores"
        )
    rows["season"] = season
    rows["source"] = "api"
    rows = rows.rename(columns={"round": "gw"}).merge(
        roster[["element", "position", "is_manager"]],
        on="element",
        how="left",
        validate="many_to_one",
    )
    if not rows.empty:
        upsert(rows.reindex(columns=MATCH_COLUMNS), "match_stats", conn)
    print(
        f"{season}: {len(rows):,} completed player-fixture rows, {len(roster):,} roster entries"
    )
    return season


def sync_current():
    with season_lock() as conn:
        metadata.create_all(conn)
        conn.commit()
        with conn.begin():
            return write_current(conn)


if __name__ == "__main__":
    sync_current()
