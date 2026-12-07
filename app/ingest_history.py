import time

import pandas as pd
from sqlalchemy import text

from app.db import engine
from app.dbutil import clean, ensure_table, upsert
from app.ingest import fetch
from app.ml_data.schema import (
    assert_bootstrap_season,
    bootstrap_deadline,
    metadata,
    season_for_deadline,
    season_lock,
)
from app.ml_data.sync_current import write_current


def known_ids(table: str, col: str = "id") -> set:
    with engine.connect() as conn:
        return {r[0] for r in conn.execute(text(f"SELECT `{col}` FROM `{table}`"))}


def write_batch(hist: list, past: list):
    if hist:
        df = clean(pd.DataFrame(hist))
        # Only keep rows whose fixture already exists (avoid foreign key violation)
        ok = df["fixture"].isin(known_ids("fixtures"))
        if (~ok).any():
            print(
                f"  ! skipping {int((~ok).sum())} rows with fixture not yet in DB "
                f"(re-run after syncing bootstrap)"
            )
        df = df[ok]
        if not df.empty:
            # A player can play 2 matches per round (double gameweek) -> key is (element, fixture)
            ensure_table(
                "player_history",
                df,
                ["element", "fixture"],
                indexes=["round", "opponent_team"],
                fks=[
                    ("element", "players", "id"),
                    ("fixture", "fixtures", "id"),
                    ("opponent_team", "teams", "id"),
                    ("round", "events", "id"),
                ],
            )
            with engine.begin() as conn:
                upsert(df, "player_history", conn)
    if past:
        df = clean(pd.DataFrame(past))
        df = df[df["element_code"].isin(known_ids("players", "code"))]
        if not df.empty:
            ensure_table(
                "player_history_past",
                df,
                ["element_code", "season_name"],
                types={"season_name": "VARCHAR(20)"},
                fks=[("element_code", "players", "code")],
            )
            with engine.begin() as conn:
                upsert(df, "player_history_past", conn)


def fetch_history(ids, batch_size, pause, include_past=True):
    hist, past, failed = [], [], []
    for i, pid in enumerate(ids, 1):
        try:
            data = fetch(f"element-summary/{pid}/")
            hist.extend(data["history"])
            if include_past:
                past.extend(data["history_past"])
        except Exception as e:  # noqa: BLE001
            failed.append(pid)
            print(f"  ! error for player {pid}: {e}")
        time.sleep(pause)

        if i % batch_size == 0 or i == len(ids):
            print(f"Processed {i}/{len(ids)} players")
    return hist, past, failed


def ingest_history(batch_size: int = 50, pause: float = 0.6, *, include_past=True, strict=False):
    with season_lock("history"):
        boot = fetch("bootstrap-static/")
        with season_lock() as conn:
            assert_bootstrap_season(conn, boot)
            ids = sorted(p["id"] for p in boot["elements"])
        hist, past, failed = fetch_history(ids, batch_size, pause, include_past)
        if strict and failed:
            raise RuntimeError(f"Player history refresh failed for {len(failed)} players")
        # Network reads can take minutes. Hold the season lock only while accessing the database.
        latest = fetch("bootstrap-static/")
        if season_for_deadline(bootstrap_deadline(boot)) != season_for_deadline(
            bootstrap_deadline(latest)
        ):
            raise RuntimeError(
                "FPL changed seasons while downloading player history. Run season rollover."
            )
        with season_lock() as conn:
            assert_bootstrap_season(conn, latest)
            conn.commit()
            write_batch(hist, past)
            metadata.create_all(conn)
            conn.commit()
            with conn.begin():
                write_current(conn, require_complete=strict)
    if failed:
        print("Failed players (re-run to retry):", failed)


if __name__ == "__main__":
    ingest_history()
