"""MySQL schema and transaction lock shared with the season-scoped FPL sync."""

from contextlib import contextmanager
from hashlib import sha256

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    inspect,
    text,
)

from app.db import engine

MATCH_INTS = (
    "total_points",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "own_goals",
    "penalties_saved",
    "penalties_missed",
    "yellow_cards",
    "red_cards",
    "saves",
    "bonus",
    "bps",
    "starts",
    "defensive_contribution",
    "clearances_blocks_interceptions",
    "recoveries",
    "tackles",
    "team_h_score",
    "team_a_score",
    "value",
    "selected",
    "transfers_balance",
    "transfers_in",
    "transfers_out",
)
MATCH_FLOATS = (
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "expected_goals",
    "expected_assists",
    "expected_goals_conceded",
    "expected_goal_involvements",
)
MATCH_KEY = ["season", "element", "fixture"]
MATCH_COLUMNS = [
    *MATCH_KEY,
    "gw",
    "kickoff_time",
    "position",
    "team_name",
    "opponent_name",
    "was_home",
    "is_manager",
    "source",
    *MATCH_INTS,
    *MATCH_FLOATS,
]
SNAPSHOT_FIELDS = (
    "ep_next",
    "form",
    "status",
    "chance_of_playing_next_round",
    "news",
    "now_cost",
    "selected_by_percent",
    "penalties_order",
    "direct_freekicks_order",
    "corners_and_indirect_freekicks_order",
)
metadata = MetaData()
table_options = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}

Table(
    "seasons",
    metadata,
    Column("season", String(7), primary_key=True),
    Column("is_current", Boolean, nullable=False),
    Column("gw1_deadline", DateTime),
    **table_options,
)
Table(
    "players_master",
    metadata,
    Column("player_key", String(255), primary_key=True),
    Column("fpl_code", BigInteger, unique=True),
    Column("display_name", String(255), nullable=False),
    **table_options,
)
Table(
    "player_seasons",
    metadata,
    Column("season", String(7), ForeignKey("seasons.season"), primary_key=True),
    Column("element", BigInteger, primary_key=True),
    Column(
        "player_key",
        String(255),
        ForeignKey("players_master.player_key"),
        nullable=False,
    ),
    Column("display_name", String(255), nullable=False),
    Column("position", String(3)),
    Column("team_name", String(100)),
    Column("is_manager", Boolean, nullable=False),
    Column("source", String(3), nullable=False),
    **table_options,
)
Table(
    "match_stats",
    metadata,
    Column("season", String(7), primary_key=True),
    Column("element", BigInteger, primary_key=True),
    Column("fixture", BigInteger, primary_key=True),
    Column("gw", Integer, nullable=False),
    Column("kickoff_time", DateTime, nullable=False, index=True),
    Column("position", String(3)),
    Column("team_name", String(100), nullable=False),
    Column("opponent_name", String(100), nullable=False),
    Column("was_home", Boolean, nullable=False),
    Column("is_manager", Boolean, nullable=False),
    Column("source", String(3), nullable=False),
    *(
        Column(name, BigInteger, nullable=name not in {"total_points", "minutes"})
        for name in MATCH_INTS
    ),
    *(Column(name, Float(precision=53)) for name in MATCH_FLOATS),
    ForeignKeyConstraint(
        ["season", "element"], ["player_seasons.season", "player_seasons.element"]
    ),
    **table_options,
)
Table(
    "deadline_snapshots",
    metadata,
    Column("season", String(7), ForeignKey("seasons.season"), primary_key=True),
    Column("gw", Integer, primary_key=True),
    Column("element", BigInteger, primary_key=True),
    Column("fpl_code", BigInteger, nullable=False),
    Column("captured_at", DateTime, nullable=False),
    Column("deadline_time", DateTime, nullable=False),
    Column("source", String(6), nullable=False),
    Column("ep_next", Float),
    Column("form", Float),
    Column("status", String(1)),
    Column("chance_of_playing_next_round", Integer),
    Column("news", Text),
    Column("now_cost", Integer),
    Column("selected_by_percent", Float),
    Column("penalties_order", Integer),
    Column("direct_freekicks_order", Integer),
    Column("corners_and_indirect_freekicks_order", Integer),
    **table_options,
)
PREDICTION_PROB_COLUMNS = ("p_play", "p_haul_5", "p_haul_8", "p_haul_10")

Table(
    "predictions",
    metadata,
    Column("season", String(7), primary_key=True),
    Column("gw", Integer, primary_key=True),
    Column("element", BigInteger, primary_key=True),
    Column("model_version", String(100), primary_key=True),
    Column("predicted_points", Float, nullable=False),
    Column("p_play", Float, nullable=True),
    Column("p_haul_5", Float, nullable=True),
    Column("p_haul_8", Float, nullable=True),
    Column("p_haul_10", Float, nullable=True),
    Column("created_at", DateTime, nullable=False),
    ForeignKeyConstraint(
        ["season", "element"], ["player_seasons.season", "player_seasons.element"]
    ),
    **table_options,
)


def ensure_prediction_columns(conn) -> list[str]:
    """Ensure optional ML probability columns exist on `predictions` table."""
    insp = inspect(conn)
    if not insp.has_table("predictions"):
        return []
    existing = {col["name"] for col in insp.get_columns("predictions")}
    added = []
    for col in PREDICTION_PROB_COLUMNS:
        if col not in existing:
            conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col} FLOAT NULL"))
            added.append(col)
    return added


@contextmanager
def season_lock(operation="season"):
    """Serialize writes or reserve a long-running ingestion for this database."""
    lock = f"fpl-{operation}-" + sha256(engine.url.database.encode()).hexdigest()[:32]
    with engine.connect() as conn:
        acquired = conn.execute(
            text("SELECT GET_LOCK(:lock, 30)"), {"lock": lock}
        ).scalar()
        conn.commit()
        if acquired != 1:
            raise RuntimeError("Another FPL sync is running. Retry after it finishes.")
        try:
            yield conn
        finally:
            conn.rollback()
            conn.execute(text("SELECT RELEASE_LOCK(:lock)"), {"lock": lock})
            conn.commit()


def utc_time(value):
    """Return a naive UTC datetime for comparison with MySQL DATETIME values."""
    return pd.to_datetime(value, utc=True).tz_localize(None).to_pydatetime()


def season_for_deadline(deadline):
    # Some seasons can open in July or September, but are named for the start year.
    year = utc_time(deadline).year
    return f"{year}-{(year + 1) % 100:02d}"


def bootstrap_deadline(bootstrap):
    return next(
        event["deadline_time"] for event in bootstrap["events"] if event["id"] == 1
    )


def database_deadline(conn):
    if inspect(conn).has_table("events"):
        return conn.execute(
            text("SELECT deadline_time FROM events WHERE id = 1")
        ).scalar()
    return None


def assert_bootstrap_season(conn, bootstrap):
    incoming = season_for_deadline(bootstrap_deadline(bootstrap))
    deadline = database_deadline(conn)
    if deadline and incoming != season_for_deadline(deadline):
        raise RuntimeError(
            f"Season changed from {season_for_deadline(deadline)} to {incoming}. "
            "Run python -m app.ml_data.season_rollover before syncing."
        )
