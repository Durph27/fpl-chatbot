"""Read chronological splits of the raw player-fixture dataset for feature engineering."""

import pandas as pd
from sqlalchemy import text

from app.db import engine


def load_matches(conn, first_season="2020-21"):
    """Return outcomes and context for completed player fixtures in kickoff order."""
    return pd.read_sql(
        text("""
        SELECT m.*, p.player_key
        FROM match_stats m
        JOIN player_seasons p USING (season, element)
        WHERE m.season >= :first_season AND m.is_manager = FALSE
        ORDER BY m.season, m.kickoff_time, m.fixture, m.element
    """),
        conn,
        params={"first_season": first_season},
    )


def load_splits(
    first_season="2020-21", validation_season="2024-25", test_season="2025-26"
):
    validate_season_order(first_season, validation_season, test_season)
    with engine.connect() as conn:
        rows = load_matches(conn, first_season)
    return split_by_season(rows, validation_season, test_season)


def validate_season_order(first_season, validation_season, test_season):
    if not first_season < validation_season < test_season:
        raise ValueError("Seasons must be ordered as first < validation < test")


def split_by_season(rows, validation_season, test_season):
    """Keep the fixed test season separate from the seasons that follow it."""
    return {
        "train": rows[rows.season < validation_season].copy(),
        "validation": rows[
            (rows.season >= validation_season) & (rows.season < test_season)
        ].copy(),
        "test": rows[rows.season == test_season].copy(),
        "live": rows[rows.season > test_season].copy(),
    }
