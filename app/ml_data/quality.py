"""Report match and identity coverage for the MySQL training data."""

from sqlalchemy import inspect, text

from app.db import engine
from app.ml_data.schema import database_deadline, season_for_deadline


def audit(conn):
    failures = []
    for row in conn.execute(
        text("""
        SELECT season, source, COUNT(*) AS matches, COUNT(DISTINCT fixture) AS fixtures,
               MAX(gw) AS last_gw, SUM(is_manager) AS manager_rows, SUM(position IS NULL) AS no_position
        FROM match_stats GROUP BY season, source ORDER BY season, source
    """)
    ):
        print(
            f"{row.season} {row.source}: {row.matches:,} rows, {row.fixtures} fixtures, "
            f"last GW {row.last_gw}, {row.manager_rows:,} manager rows, {row.no_position:,} missing positions"
        )

    fixture_errors = conn.execute(
        text("""
        SELECT COUNT(*) FROM (
            SELECT season, fixture FROM match_stats GROUP BY season, fixture
            HAVING COUNT(DISTINCT team_name) <> 2 OR COUNT(DISTINCT opponent_name) <> 2
                OR COUNT(DISTINCT was_home) <> 2
                OR COUNT(DISTINCT gw) <> 1 OR COUNT(DISTINCT kickoff_time) <> 1
                OR SUM(team_name = opponent_name) > 0
                OR MAX(IF(was_home, team_name, NULL)) <> MAX(IF(NOT was_home, opponent_name, NULL))
                OR MAX(IF(NOT was_home, team_name, NULL)) <> MAX(IF(was_home, opponent_name, NULL))
        ) bad
    """)
    ).scalar_one()
    duplicates = conn.execute(
        text("""
        SELECT COUNT(*) FROM (
            SELECT season, element, fixture FROM match_stats
            GROUP BY season, element, fixture HAVING COUNT(*) > 1
        ) bad
    """)
    ).scalar_one()
    print(f"Duplicate keys: {duplicates}. Invalid fixtures: {fixture_errors}.")
    if duplicates or fixture_errors:
        failures.append("Invalid match keys or fixtures")

    for row in conn.execute(
        text("""
        SELECT ps.source, COUNT(*) AS entries, COUNT(pm.fpl_code) AS linked,
               COUNT(DISTINCT pm.fpl_code) AS codes
        FROM player_seasons ps JOIN players_master pm USING (player_key)
        WHERE NOT ps.is_manager GROUP BY ps.source
    """)
    ):
        print(
            f"{row.source} identities: {row.linked:,}/{row.entries:,} linked to {row.codes:,} FPL codes, "
            f"{row.entries - row.linked:,} with a fallback key"
        )

    if inspect(conn).has_table("player_history_past"):
        compared, differences = conn.execute(
            text("""
            SELECT COUNT(*), COALESCE(SUM(t.points <> h.total_points OR t.minutes <> h.minutes), 0)
            FROM (
                SELECT m.season, p.fpl_code, SUM(m.total_points) AS points, SUM(m.minutes) AS minutes
                FROM match_stats m JOIN player_seasons ps USING (season, element)
                JOIN players_master p USING (player_key)
                WHERE m.source = 'csv' AND p.fpl_code IS NOT NULL AND NOT m.is_manager
                GROUP BY m.season, p.fpl_code
            ) t JOIN player_history_past h
            ON h.season_name = REPLACE(t.season, '-', '/') AND h.element_code = t.fpl_code
        """)
        ).one()
        print(
            f"Historical season totals: {compared:,} compared, {differences} differ from FPL."
        )
        if differences:
            failures.append("Historical points or minutes differ from FPL")

    deadline = database_deadline(conn)
    if deadline and inspect(conn).has_table("player_history"):
        source, archived, mismatches = conn.execute(
            text("""
            SELECT COUNT(*), COUNT(m.fixture),
                   COALESCE(SUM(m.total_points <> h.total_points OR m.minutes <> h.minutes), 0)
            FROM player_history h
            JOIN fixtures f ON f.id = h.fixture AND f.finished = TRUE
            LEFT JOIN match_stats m ON m.season = :s AND m.element = h.element AND m.fixture = h.fixture
        """),
            {"s": season_for_deadline(deadline)},
        ).one()
        stored = conn.execute(
            text("SELECT COUNT(*) FROM match_stats WHERE season = :s"),
            {"s": season_for_deadline(deadline)},
        ).scalar_one()
        print(
            f"Current completed history: {archived:,}/{source:,} copied, {mismatches} outcomes differ."
        )
        if mismatches or source != archived or stored != archived:
            failures.append("Current history differs from its archive")

    for row in conn.execute(
        text("""
        SELECT season, gw, MIN(source) AS source, COUNT(*) AS players,
               MIN(TIMESTAMPDIFF(MINUTE, captured_at, deadline_time)) AS lead_minutes,
               COUNT(DISTINCT captured_at) AS batches,
               SUM(captured_at >= deadline_time) AS late
        FROM deadline_snapshots GROUP BY season, gw ORDER BY season, gw
    """)
    ):
        print(
            f"{row.season} GW{row.gw} {row.source}: {row.players} forecasts, "
            f"{row.lead_minutes} minutes before deadline"
        )
        if row.late or row.batches != 1:
            failures.append(f"Invalid snapshot timestamps for {row.season} GW{row.gw}")
    return failures


def main():
    with engine.connect() as conn:
        failures = audit(conn)
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
