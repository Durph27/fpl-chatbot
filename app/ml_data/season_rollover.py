"""Archive the old season and refresh season-local MySQL tables when FPL resets."""

import argparse

from sqlalchemy import inspect, text

from app.ingest import fetch, prepare_bootstrap, save_raw, write_bootstrap
from app.ml_data.schema import (
    bootstrap_deadline,
    database_deadline,
    metadata,
    season_for_deadline,
    season_lock,
)
from app.ml_data.sync_current import write_current

# Delete dependent caches before their referenced players, fixtures, teams and events.
SEASON_TABLES = (
    "manager_squads",
    "manager_gw_history",
    "manager_chips",
    "managers",
    "player_snapshots",
    "player_history_past",
    "player_history",
    "fixture_stats",
    "fixtures",
    "players",
    "chips",
    "phases",
    "events",
    "teams",
    "element_types",
)


def check_final_history(conn):
    tables = inspect(conn)
    if not tables.has_table("player_history"):
        raise RuntimeError(
            "No cached history to archive. Restore the final old-season sync first."
        )
    fixtures = conn.execute(
        text("""
        SELECT COUNT(*) AS fixtures, SUM(f.finished = TRUE AND coverage.teams = 2) AS covered
        FROM fixtures f
        LEFT JOIN (
            SELECT fixture, COUNT(DISTINCT was_home) AS teams
            FROM player_history WHERE team_a_score IS NOT NULL AND team_h_score IS NOT NULL
            GROUP BY fixture
        ) coverage ON coverage.fixture = f.id
    """)
    ).one()
    if not fixtures.fixtures or fixtures.fixtures != fixtures.covered:
        raise RuntimeError(
            f"Final old-season history is incomplete ({fixtures.covered or 0}/"
            f"{fixtures.fixtures} fixtures complete with both teams)."
        )
    mismatches = conn.execute(
        text("""
        SELECT COUNT(*) FROM players p
        LEFT JOIN (
            SELECT element, SUM(total_points) AS points, SUM(minutes) AS minutes
            FROM player_history GROUP BY element
        ) h ON h.element = p.id
        WHERE p.total_points <> COALESCE(h.points, 0) OR p.minutes <> COALESCE(h.minutes, 0)
    """)
    ).scalar_one()
    if mismatches:
        raise RuntimeError(
            f"{mismatches} old-season players have incomplete or inconsistent totals."
        )


def rollover(apply=False):
    boot = fetch("bootstrap-static/")
    incoming = season_for_deadline(bootstrap_deadline(boot))
    with season_lock() as conn:
        deadline = database_deadline(conn)
        if not deadline:
            print("No cached season. Initialize it with python -m app.ingest.")
            return
        previous = season_for_deadline(deadline)
        if incoming == previous:
            print(f"FPL and MySQL both show {previous}. No rollover needed.")
            return
        if incoming < previous:
            raise RuntimeError(
                f"FPL returned {incoming}, older than cached season {previous}."
            )
        check_final_history(conn)
        if not apply:
            print(f"Ready to archive {previous} and load {incoming}.")
            print("Season-local tables to reset: " + ", ".join(SEASON_TABLES))
            return

        conn.commit()
        fixtures = fetch("fixtures/")
        if not fixtures:
            raise RuntimeError("The new season's fixtures are not available yet.")
        specs = prepare_bootstrap(boot, fixtures)
        metadata.create_all(conn)
        conn.commit()
        with conn.begin():
            write_current(conn)
            db = inspect(conn)
            for table in SEASON_TABLES:
                if db.has_table(table):
                    conn.execute(text(f"DELETE FROM `{table}`"))
            write_bootstrap(conn, specs)
            write_current(conn)
    save_raw("bootstrap", boot)
    save_raw("fixtures", fixtures)
    print(f"Archived {previous} and loaded {incoming}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="reset season-local tables after a complete archive",
    )
    rollover(parser.parse_args().apply)


if __name__ == "__main__":
    main()
