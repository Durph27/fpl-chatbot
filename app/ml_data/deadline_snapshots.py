"""Archive real FPL bootstrap forecasts taken before their advertised deadline."""

import argparse
import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import inspect, text

from app.dbutil import upsert
from app.ml_data.schema import (
    SNAPSHOT_FIELDS,
    bootstrap_deadline,
    metadata,
    season_for_deadline,
    season_lock,
    utc_time,
)

WINDOW = timedelta(hours=1)
RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def snapshot_frame(boot, captured_at, source, window=None):
    event = next((event for event in boot["events"] if event.get("is_next")), None)
    if event is None:
        return None
    captured = utc_time(captured_at)
    deadline = utc_time(event["deadline_time"])
    if captured >= deadline or (window is not None and deadline - captured > window):
        return None
    columns = ["id", "code", *SNAPSHOT_FIELDS]
    rows = (
        pd.DataFrame(boot["elements"])
        .reindex(columns=columns)
        .rename(columns={"id": "element", "code": "fpl_code"})
    )
    if (
        rows.empty
        or rows[["element", "fpl_code"]].isna().any().any()
        or rows["element"].duplicated().any()
    ):
        raise ValueError("Bootstrap is missing valid, unique snapshot player IDs")
    rows["season"] = season_for_deadline(bootstrap_deadline(boot))
    rows["gw"] = event["id"]
    rows["captured_at"] = captured
    rows["deadline_time"] = deadline
    rows["source"] = source
    return rows


def write_snapshot(conn, rows):
    if rows is None:
        return 0
    snapshot = rows.iloc[0]
    key = {"season": snapshot["season"], "gw": int(snapshot["gw"])}
    current = conn.execute(
        text(
            "SELECT MAX(captured_at) FROM deadline_snapshots WHERE season = :season AND gw = :gw"
        ),
        key,
    ).scalar()
    if current is not None and current >= snapshot["captured_at"]:
        return 0

    conn.execute(
        text("""
        INSERT INTO seasons (season, is_current) VALUES (:season, FALSE)
        ON DUPLICATE KEY UPDATE season = season
    """),
        {"season": key["season"]},
    )
    # Replace the entire batch atomically, including players that disappeared from bootstrap.
    conn.execute(
        text("DELETE FROM deadline_snapshots WHERE season = :season AND gw = :gw"), key
    )
    upsert(rows, "deadline_snapshots", conn)
    lead = snapshot["deadline_time"] - snapshot["captured_at"]
    print(
        f"{key['season']} GW{key['gw']}: {len(rows)} {snapshot['source']} snapshots, {lead} before deadline"
    )
    return len(rows)


def backfill(raw_dir=RAW):
    latest = {}
    for path in sorted(raw_dir.glob("bootstrap_*.json.gz")):
        # The old archive records only the UTC minute. Use its upper bound.
        stamp = path.name.removeprefix("bootstrap_").removesuffix(".json.gz")
        captured_at = datetime.strptime(stamp, "%Y%m%d_%H%M") + timedelta(seconds=59)
        with gzip.open(path, "rt", encoding="utf-8") as file:
            rows = snapshot_frame(json.load(file), captured_at, "raw")
        if rows is not None:
            latest[(rows.iloc[0]["season"], rows.iloc[0]["gw"])] = rows
    with season_lock() as conn:
        metadata.create_all(conn)
        conn.commit()
        with conn.begin():
            posted = sum(write_snapshot(conn, rows) for rows in latest.values())
    print(f"{len(latest)} eligible gameweeks in raw archives, {posted} rows written")


def capture(scheduled=False):
    from app.db import engine
    from app.ingest import fetch

    if scheduled:
        now = utc_time(datetime.now(UTC))
        # Avoid hitting FPL every time the scheduler runs. Confirm the deadline with
        # the fresh bootstrap before persisting any forecasts.
        with engine.connect() as conn:
            if not inspect(conn).has_table("events"):
                return
            upcoming = conn.execute(
                text(
                    "SELECT MIN(deadline_time) FROM events WHERE deadline_time > :now"
                ),
                {"now": now},
            ).scalar()
        near_cached_deadline = (
            upcoming is not None and upcoming - now <= WINDOW + timedelta(minutes=10)
        )
        # Check once an hour even when the cached deadline is stale or has passed.
        if not near_cached_deadline and now.minute >= 10:
            return
    boot = fetch("bootstrap-static/")
    rows = snapshot_frame(boot, datetime.now(UTC), "api", window=WINDOW)
    if rows is None:
        print("No FPL gameweek in the final hour before its deadline.")
        return
    with season_lock() as conn:
        metadata.create_all(conn)
        conn.commit()
        with conn.begin():
            write_snapshot(conn, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("backfill").add_argument("--raw-dir", type=Path, default=RAW)
    commands.add_parser("capture").add_argument("--scheduled", action="store_true")
    args = parser.parse_args()
    if args.command == "backfill":
        backfill(args.raw_dir)
    else:
        capture(args.scheduled)


if __name__ == "__main__":
    main()
