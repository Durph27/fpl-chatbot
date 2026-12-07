"""Publish M5 ensemble xPts and return probabilities to MySQL `predictions`."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.db import engine
from app.dbutil import upsert
from app.ml.features import RESULT_DELAY
from app.ml.optimize_xpts import (
    DEFAULT_ENSEMBLE_PATH,
    EnsembleXptsModel,
    enforce_return_hierarchy,
    live_predict,
)
from app.ml.player_events import DEFAULT_MODEL_PATH, PlayerEventModel
from app.ml.production import load_production
from app.ml_data.schema import (
    database_deadline,
    ensure_prediction_columns,
    metadata,
    season_for_deadline,
)
from app.ml_data.sync_current import current_roster

PREDICTIONS = metadata.tables["predictions"]


def resolve_target_gw_and_as_of(
    conn, gw: int | None = None, as_of: str | None = None
) -> tuple[int, pd.Timestamp]:
    """Resolve the target starting GW and naive UTC cutoff for cached DB snapshots."""
    if gw is None:
        row = conn.execute(
            text(
                """
                SELECT id, deadline_time FROM (
                    SELECT id, deadline_time, 1 AS prio FROM events WHERE is_next = 1
                    UNION ALL
                    SELECT id, deadline_time, 2 AS prio FROM events WHERE deadline_time > UTC_TIMESTAMP()
                    UNION ALL
                    SELECT id, deadline_time, 3 AS prio FROM events WHERE finished = 0
                ) t
                ORDER BY prio ASC, id ASC
                LIMIT 1
                """
            )
        ).fetchone()
    else:
        row = conn.execute(
            text("SELECT id, deadline_time FROM events WHERE id = :gw LIMIT 1"),
            {"gw": int(gw)},
        ).fetchone()

    if row is None:
        raise ValueError("No open or upcoming Gameweek found in MySQL `events`.")

    target_gw = int(row[0])
    deadline = pd.to_datetime(row[1], utc=True).tz_convert(None) if row[1] else None

    if as_of is not None:
        resolved_as_of = pd.to_datetime(as_of, utc=True).tz_convert(None)
    else:
        now_utc = pd.Timestamp.now(tz="UTC").tz_convert(None)
        if deadline is not None and deadline <= now_utc:
            # Clamp cached snapshots just before the target GW deadline so
            # plan_gameweeks treats the cached `is_next` GW as forecastable.
            resolved_as_of = deadline - pd.Timedelta(minutes=1)
        else:
            resolved_as_of = now_utc

    return target_gw, resolved_as_of


def _combined_gw_prob(probs: list[float]) -> float:
    clipped = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - clipped))


def aggregate_weekly_predictions(
    fixture_preds: pd.DataFrame | list[dict[str, Any]],
    roster: pd.DataFrame,
    season: str,
    gameweeks: list[int],
    model_version: str,
    created_at: datetime,
) -> pd.DataFrame:
    """Aggregate fixture-level ML predictions into `(season, gw, element)` weekly rows."""
    players = roster.loc[~roster["is_manager"].astype(bool), ["element"]].drop_duplicates()
    elements = [int(el) for el in players["element"].tolist()]

    preds_df = (
        pd.DataFrame(fixture_preds)
        if not isinstance(fixture_preds, pd.DataFrame)
        else fixture_preds.copy()
    )

    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    if not preds_df.empty:
        for row in preds_df.to_dict(orient="records"):
            key = (int(row["gw"]), int(row["element"]))
            grouped.setdefault(key, []).append(row)

    rows: list[dict[str, Any]] = []
    for gw in gameweeks:
        gw_int = int(gw)
        for element in elements:
            matches = grouped.get((gw_int, element))
            if not matches:
                rows.append(
                    {
                        "season": season,
                        "gw": gw_int,
                        "element": element,
                        "model_version": model_version,
                        "predicted_points": 0.0,
                        "p_play": 0.0,
                        "p_haul_5": 0.0,
                        "p_haul_8": 0.0,
                        "p_haul_10": 0.0,
                        "created_at": created_at,
                    }
                )
                continue

            pts = sum(float(m.get("xpts_adjusted") or 0.0) for m in matches)
            p_play = _combined_gw_prob([float(m.get("p_play") or 0.0) for m in matches])
            p5_raw = _combined_gw_prob(
                [float(m.get("p_haul_5_adjusted") or 0.0) for m in matches]
            )
            p8_raw = _combined_gw_prob(
                [float(m.get("p_haul_8_adjusted") or 0.0) for m in matches]
            )
            p10_raw = _combined_gw_prob(
                [float(m.get("p_haul_10_adjusted") or 0.0) for m in matches]
            )
            p5, p8, p10 = enforce_return_hierarchy([p5_raw], [p8_raw], [p10_raw])
            rows.append(
                {
                    "season": season,
                    "gw": gw_int,
                    "element": element,
                    "model_version": model_version,
                    "predicted_points": round(pts, 4),
                    "p_play": round(float(p_play), 4),
                    "p_haul_5": round(float(p5[0]), 4),
                    "p_haul_8": round(float(p8[0]), 4),
                    "p_haul_10": round(float(p10[0]), 4),
                    "created_at": created_at,
                }
            )

    return pd.DataFrame(rows)


def _upsert_predictions(df: pd.DataFrame, conn) -> None:
    if df.empty:
        return
    if conn.dialect.name == "sqlite":
        records = df.to_dict(orient="records")
        stmt = sqlite_insert(PREDICTIONS).values(records)
        stmt = stmt.on_conflict_do_update(
            index_elements=["season", "gw", "element", "model_version"],
            set_={
                col: stmt.excluded[col]
                for col in (
                    "predicted_points",
                    "p_play",
                    "p_haul_5",
                    "p_haul_8",
                    "p_haul_10",
                    "created_at",
                )
            },
        )
        conn.execute(stmt)
        return
    upsert(df, "predictions", conn, chunk=500)


def publish_predictions(
    conn=None,
    *,
    horizon: int = 5,
    gw: int | None = None,
    as_of: str | None = None,
    event_model_path: Path | None = None,
    ensemble_model_path: Path | None = None,
) -> dict[str, Any]:
    """Run live M5 ensemble prediction and upsert weekly rows into `predictions`."""
    production = (
        load_production()
        if event_model_path is None and ensemble_model_path is None
        else None
    )
    if production is None:
        event_model = PlayerEventModel.load(event_model_path or DEFAULT_MODEL_PATH)
        ens_model = EnsembleXptsModel.load(ensemble_model_path or DEFAULT_ENSEMBLE_PATH)
    else:
        event_model = PlayerEventModel(production["events"])
        ens_model = EnsembleXptsModel(production["ensemble"])
    if ens_model.artifact["upstream_event_model"] != event_model.artifact["model_version"]:
        raise ValueError("Player-event and ensemble model versions do not match")

    def _run(active_conn) -> dict[str, Any]:
        ensure_prediction_columns(active_conn)
        first = database_deadline(active_conn)
        if first is None:
            raise ValueError("MySQL has no current season deadline.")
        season = season_for_deadline(first)
        target_gw, resolved_as_of = resolve_target_gw_and_as_of(
            active_conn, gw=gw, as_of=as_of
        )
        if (
            production
            and pd.Timestamp(production["data_through_utc"]) + RESULT_DELAY >= resolved_as_of
        ):
            raise ValueError("Production training contains results at or after the forecast cutoff")
        forecast = live_predict(
            active_conn,
            event_model,
            ens_model,
            resolved_as_of,
            horizon=horizon,
            gw=target_gw,
        )
        roster = current_roster(active_conn, season)
        created_at = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
        weekly_df = aggregate_weekly_predictions(
            forecast["predictions"],
            roster,
            season=season,
            gameweeks=forecast["gameweeks"],
            model_version=forecast["model_version"],
            created_at=created_at,
        )
        _upsert_predictions(weekly_df, active_conn)
        active_conn.commit()
        return {
            "season": season,
            "model_version": forecast["model_version"],
            "as_of": resolved_as_of.tz_localize("UTC").isoformat(),
            "gameweeks": forecast["gameweeks"],
            "rows_written": int(len(weekly_df)),
        }

    if conn is not None:
        return _run(conn)

    with engine.connect() as own_conn:
        return _run(own_conn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--gw", type=int)
    parser.add_argument("--as-of", help="ISO 8601 UTC cutoff")
    parser.add_argument("--event-model", type=Path)
    parser.add_argument("--ensemble-model", type=Path)
    args = parser.parse_args()
    summary = publish_predictions(
        horizon=args.horizon,
        gw=args.gw,
        as_of=args.as_of,
        event_model_path=args.event_model,
        ensemble_model_path=args.ensemble_model,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
