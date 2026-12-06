"""Audit FPL scoring and project fixture, Gameweek and horizon points."""

import argparse
import json
from pathlib import Path

import pandas as pd

from app.db import engine
from app.ml.event_context import BLOCK_GAMEWEEKS, upstream_context
from app.ml.event_data import build_event_rows, scheduled_event_rows
from app.ml.expected_points import (
    SCORING_VERSION,
    project_fixture_points,
    rare_event_rates,
)
from app.ml.features import PLAYER_POSITIONS, RESULT_DELAY
from app.ml.player_events import DEFAULT_MODEL_PATH, PlayerEventModel
from app.ml.points_horizon import aggregate_gameweeks, horizon_totals, plan_gameweeks
from app.ml.scoring_rules import COMPONENTS, actual_components
from app.ml.team_data import (
    build_team_features,
    forecast_coverage,
    future_team_rows,
    load_cached_schedule,
    load_fixture_archive,
)
from app.ml_data.dataset import load_matches
from app.ml_data.schema import MATCH_KEY, database_deadline, season_for_deadline
from app.ml_data.sync_current import current_roster


def audit_rules(matches):
    rows = matches.loc[
        matches["position"].replace({"GKP": "GK"}).isin(PLAYER_POSITIONS)
    ]
    computed = actual_components(rows).sum(axis=1, min_count=len(COMPONENTS))
    comparison = rows[[*MATCH_KEY, "total_points"]].assign(
        computed=computed,
        matched=computed.eq(rows["total_points"]),
        missing=computed.isna(),
    )
    summary = comparison.groupby("season").agg(
        rows=("element", "size"), matched=("matched", "sum"), missing=("missing", "sum")
    )
    summary["different"] = summary["rows"] - summary["matched"] - summary["missing"]
    return {
        "seasons": summary.reset_index().to_dict(orient="records"),
        "examples": _records(comparison.loc[~comparison["matched"]].head(20)),
    }


def completed_at(rows, as_of):
    kickoff = pd.to_datetime(rows["kickoff_time"], utc=True).dt.tz_convert(None)
    return rows.loc[kickoff + RESULT_DELAY < as_of]


def _fixture_projection(history, teams, targets, target_teams, model):
    context = upstream_context(history, teams, targets, target_teams)
    events = model.predict(context)
    points = project_fixture_points(context, events, rare_event_rates(context, history))
    return points.assign(
        p_play=events["p_play"],
        p_60=events["p_60"],
        opponent_expected_goals=context["opponent_expected_goals"],
    )


def live_forecast(conn, model, as_of, horizon, gw=None, element=None):
    first = database_deadline(conn)
    if first is None:
        raise ValueError("MySQL has no current season deadline")
    season = season_for_deadline(first)
    archive, deadlines, snapshots = load_fixture_archive(conn)
    schedule = load_cached_schedule(conn, season)
    official = deadlines.loc[
        deadlines["season"].eq(season) & deadlines["deadline_source"].eq("events"),
        ["gw", "deadline_time"],
    ].copy()
    official["deadline_time"] = pd.to_datetime(
        official["deadline_time"], utc=True
    ).dt.tz_convert(None)
    weeks, targets, pending, unassigned = plan_gameweeks(
        schedule, official, as_of, horizon, gw
    )
    roster = current_roster(conn, season)
    if (
        element is not None
        and not roster.loc[~roster["is_manager"], "element"].eq(element).any()
    ):
        raise ValueError(f"FPL player {element} is missing from the cached roster")
    coverage = forecast_coverage(
        archive.loc[archive["season"].eq(season)], schedule, as_of
    )
    history_matches = completed_at(load_matches(conn), as_of)
    archive_history = completed_at(archive, as_of)
    points = pd.DataFrame(columns=MATCH_KEY)
    players = pd.DataFrame()
    if not targets.empty:
        history = build_event_rows(
            history_matches, deadlines, snapshots, include_rare=True
        )
        teams = build_team_features(archive_history, deadlines, snapshots)
        prior_seasons = sorted(s for s in archive_history["season"].unique() if s < season)
        previous_clubs = (
            set(archive_history.loc[archive_history["season"].eq(prior_seasons[-1]), "home_team"])
            | set(archive_history.loc[archive_history["season"].eq(prior_seasons[-1]), "away_team"])
            if prior_seasons
            else None
        )
        target_teams = future_team_rows(
            archive_history.loc[archive_history["season"].eq(season)],
            targets,
            deadlines,
            snapshots,
            as_of,
            previous_clubs=previous_clubs,
        )
        players = scheduled_event_rows(
            roster,
            history_matches,
            target_teams,
            deadlines,
            snapshots,
            as_of,
            include_rare=True,
        )
        points = _fixture_projection(history, teams, players, target_teams, model)
    weekly, catalog_complete = aggregate_gameweeks(
        roster, weeks, points, players, schedule, pending, unassigned
    )
    if element is not None:
        points = points.loc[points["element"].eq(element)]
        weekly = weekly.loc[weekly["element"].eq(element)]
    totals = horizon_totals(weekly, horizon)
    return {
        "model_version": model.artifact["model_version"],
        "scoring_version": SCORING_VERSION,
        "season": season,
        "as_of": as_of.tz_localize("UTC").isoformat(),
        "requested_gameweeks": horizon,
        "gameweeks": weeks["gw"].tolist(),
        "fixture_catalog_complete": catalog_complete,
        "pending_fixture_ids": pending["fixture"].tolist(),
        "unassigned_fixture_ids": unassigned["fixture"].tolist(),
        **coverage,
        "fixtures": _records(points),
        "weekly": _records(weekly),
        "totals": _records(totals),
    }


def diagnostics(matches, team_archive, deadlines, snapshots, model):
    history = build_event_rows(matches, deadlines, snapshots, include_rare=True)
    teams = build_team_features(team_archive, deadlines, snapshots)
    heldout = history.loc[history["season"].isin(("2025-26", "2026-27"))]
    parts = []
    for (season, block), targets in heldout.groupby(
        ["season", (heldout["gw"] - 1) // BLOCK_GAMEWEEKS], sort=True
    ):
        target_teams = teams.loc[
            teams["season"].eq(season)
            & ((teams["gw"] - 1) // BLOCK_GAMEWEEKS).eq(block)
        ]
        parts.append(_fixture_projection(history, teams, targets, target_teams, model))
    points = pd.concat(parts)
    raw = matches.loc[matches["season"].isin(("2025-26", "2026-27"))]
    actual = raw[[*MATCH_KEY, "total_points"]].join(actual_components(raw))
    merged = points.merge(
        actual, on=MATCH_KEY, validate="one_to_one", suffixes=("_pred", "_actual")
    )
    merged["defcon_evaluation"] = "test"
    archival = merged["season"].eq("2025-26")
    merged.loc[archival & merged["gw"].le(30), "defcon_evaluation"] = "train"
    merged.loc[archival & merged["gw"].gt(30), "defcon_evaluation"] = "validation"
    summaries = []
    for (season, position), group in merged.groupby(["season", "position"], sort=True):
        difference = group["xpts_raw"] - group["total_points"]
        summaries.append(
            {
                "season": season,
                "position": position,
                "rows": len(group),
                "last_gw": int(group["gw"].max()),
                "mean_error": float(difference.mean()),
                "mae": float(difference.abs().mean()),
                "component_bias": {
                    name: float(
                        (group[f"{name}_pred"] - group[f"{name}_actual"]).mean()
                    )
                    for name in COMPONENTS
                },
            }
        )
    defcon_scope = merged.loc[merged["position"].ne("GK")]
    return {
        "model_version": model.artifact["model_version"],
        "scoring_version": SCORING_VERSION,
        "positions": summaries,
        "defcon": [
            {
                "season": season,
                "split": split,
                "rows": len(group),
                "actual_points": float(group["defcon_points_actual"].sum()),
                "predicted_points": float(group["defcon_points_pred"].sum()),
            }
            for (season, split), group in defcon_scope.groupby(
                ["season", "defcon_evaluation"]
            )
        ],
    }


def _records(rows):
    return json.loads(
        rows.to_json(orient="records", date_format="iso", double_precision=12)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "audit-rules", "diagnose"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--horizon", type=int, choices=(1, 5, 8), default=8)
    parser.add_argument("--gw", type=int, help="First open Gameweek")
    parser.add_argument(
        "--element", type=int, help="Limit the output to one FPL player"
    )
    parser.add_argument(
        "--as-of", help="ISO 8601 UTC cutoff applied to the current MySQL cache"
    )
    args = parser.parse_args()
    if args.action != "predict" and any(
        value is not None for value in (args.gw, args.element, args.as_of)
    ):
        parser.error("--gw, --element and --as-of apply only to predict")
    model = PlayerEventModel.load(args.model) if args.action != "audit-rules" else None
    with engine.connect() as conn:
        if args.action == "predict":
            now = (
                pd.to_datetime(args.as_of, utc=True)
                if args.as_of
                else pd.Timestamp.now(tz="UTC")
            )
            result = live_forecast(
                conn, model, now.tz_convert(None), args.horizon, args.gw, args.element
            )
        else:
            matches = load_matches(conn)
            archive = load_fixture_archive(conn) if args.action == "diagnose" else None
    if args.action == "audit-rules":
        result = audit_rules(matches)
    elif args.action == "diagnose":
        result = diagnostics(matches, *archive, model)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
