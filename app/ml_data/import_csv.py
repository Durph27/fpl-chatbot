"""Import historical player fixtures into MySQL: python -m app.ml_data.import_csv."""

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import inspect, text

from app.dbutil import upsert
from app.ml_data.players import clean_name, identify_players, write_players
from app.ml_data.schema import (
    MATCH_COLUMNS, MATCH_FLOATS, MATCH_INTS, MATCH_KEY, database_deadline, metadata,
    season_for_deadline, season_lock,
)

CSV = Path(__file__).resolve().parents[2] / "data" / "all_seasonal_data.csv"
LEGACY_TEAMS = Path(__file__).with_name("legacy_teams.csv")


def add_teams(rows):
    fixture_side = ["season", "fixture", "was_home"]
    side_rows = rows[[*fixture_side, "opponent_team", "team"]]
    sides = side_rows.groupby(fixture_side, as_index=False).first()
    if side_rows.groupby(fixture_side)[["opponent_team", "team"]].nunique().gt(1).any().any():
        raise ValueError("Conflicting team or opponent IDs on the same side of a fixture")

    # For a home row, the away row carries the home team's FPL ID, and vice versa.
    other = sides[[*fixture_side, "opponent_team"]].copy()
    other["was_home"] = ~other["was_home"]
    sides = sides.merge(other.rename(columns={"opponent_team": "team_id"}),
                        on=fixture_side, validate="one_to_one")
    named = sides[["season", "team_id", "team"]].dropna().drop_duplicates()
    named = named.rename(columns={"team": "team_name"})
    lookup = pd.concat([named, pd.read_csv(LEGACY_TEAMS)], ignore_index=True).drop_duplicates()
    sides = sides.drop(columns="team").merge(lookup, on=["season", "team_id"],
                                             how="left", validate="many_to_one")
    opponents = lookup.rename(columns={"team_id": "opponent_team", "team_name": "opponent_name"})
    sides = sides.merge(opponents, on=["season", "opponent_team"], how="left", validate="many_to_one")
    fixtures = sides.groupby(["season", "fixture"])
    if (sides[["team_name", "opponent_name"]].isna().any().any()
            or not fixtures["team_name"].nunique().eq(2).all()):
        raise ValueError("A fixture could not be resolved to two named teams")
    return rows.merge(sides[[*fixture_side, "team_name", "opponent_name"]],
                      on=fixture_side, how="left", validate="many_to_one")


def read_csv(path):
    wanted = {
        *MATCH_KEY, *MATCH_INTS, *MATCH_FLOATS, "name", "round", "GW", "kickoff_time",
        "position", "was_home", "team", "opponent_team",
    }
    # Retain all fields while checking exact duplicates; source differences count as conflicts.
    rows = pd.read_csv(path, low_memory=False)
    print(f"CSV input: {len(rows):,} rows")
    exact = int(rows.duplicated().sum())
    rows = rows.drop_duplicates().reindex(columns=sorted(wanted))
    has_score = rows[["team_h_score", "team_a_score"]].notna().all(axis=1)
    unplayed = int((~has_score).sum())
    rows = rows.loc[has_score].copy()
    print(f"CSV removals: {exact:,} exact duplicates, {unplayed:,} unplayed placeholder rows")
    if (rows[MATCH_KEY + ["name", "kickoff_time", "round", "minutes", "total_points"]]
            .isna().any().any() or rows.duplicated(MATCH_KEY).any()
            or not rows["season"].str.fullmatch(r"20\d{2}-\d{2}").all()
            or not rows["was_home"].isin([True, False]).all()
            or not rows["round"].eq(rows["GW"]).all()):
        raise ValueError("CSV contains missing keys/labels or conflicting completed fixtures")
    rows["was_home"] = rows["was_home"].astype(bool)
    rows["kickoff_time"] = pd.to_datetime(rows["kickoff_time"], utc=True).dt.tz_localize(None)
    rows["is_manager"] = rows["position"].eq("AM").fillna(False)
    rows["position"] = rows["position"].replace({"GKP": "GK", "AM": "MID"})
    rows["source"] = "csv"
    rows = add_teams(rows.rename(columns={"round": "gw"}))
    return rows.sort_values(["season", "kickoff_time", "fixture", "element"], ignore_index=True)


def csv_players(rows):
    keys = ["season", "element"]
    profiles = rows.drop_duplicates(keys, keep="last")[
        [*keys, "name", "position", "team_name", "is_manager", "source"]
    ].rename(columns={"name": "display_name"}).copy()
    profiles["display_name"] = profiles["display_name"].map(clean_name)
    totals = rows.groupby(keys, as_index=False)[["total_points", "minutes"]].sum()
    return profiles.merge(totals, on=keys, validate="one_to_one")


def import_csv(path=CSV):
    rows = read_csv(path)
    with season_lock() as conn:
        metadata.create_all(conn)
        conn.commit()
        with conn.begin():
            deadline = database_deadline(conn)
            api_seasons = set(conn.execute(text(
                "SELECT DISTINCT season FROM player_seasons WHERE source = 'api'"
            )).scalars())
            if deadline:
                api_seasons.add(season_for_deadline(deadline))
            skipped = sorted(set(rows["season"]) & api_seasons)
            if skipped:
                print("Keeping API data for " + ", ".join(skipped))
                rows = rows[~rows["season"].isin(skipped)]
            if rows.empty:
                return
            db = inspect(conn)
            catalog = pd.read_sql("SELECT * FROM players", conn) if db.has_table("players") else pd.DataFrame()
            past = (pd.read_sql("SELECT * FROM player_history_past", conn)
                    if db.has_table("player_history_past") else pd.DataFrame())
            confirmed = {(s, e): c for s, e, c in conn.execute(text(
                "SELECT ps.season, ps.element, pm.fpl_code FROM player_seasons ps "
                "JOIN players_master pm USING (player_key) "
                "WHERE ps.source = 'csv' AND pm.fpl_code IS NOT NULL"
            ))}
            players = identify_players(csv_players(rows), rows, catalog, past, confirmed)
            seasons = pd.DataFrame({"season": rows["season"].unique(), "is_current": False})
            upsert(seasons, "seasons", conn)
            write_players(conn, players)
            upsert(rows[MATCH_COLUMNS], "match_stats", conn)
            for season, group in rows.groupby("season"):
                ids = players[players["season"].eq(season) & ~players["is_manager"]]
                print(f"  {season}: {len(group):,} fixtures per player, "
                      f"{ids.fpl_code.count()}/{len(ids)} players linked by FPL code")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV)
    args = parser.parse_args()
    import_csv(args.csv)


if __name__ == "__main__":
    main()
