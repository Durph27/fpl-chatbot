"""Freeze the original 2025/26 evaluation for offline reproduction."""

import gzip
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sqlalchemy import text

from app.db import engine
from app.ml.optimize_xpts import (
    DEFAULT_ENSEMBLE_PATH,
    TEST_SEASON,
    EnsembleXptsModel,
    _prepare_dataset,
    compute_haul_metrics,
    compute_regression_metrics,
)
from app.ml.player_events import DEFAULT_MODEL_PATH, PlayerEventModel
from app.ml.scoring_rules import COMPONENTS
from app.ml_data.dataset import load_matches
from app.ml_data.schema import MATCH_KEY

DESTINATION = Path("docs/model-evaluation/2025-26")
OFFICIAL_SOURCE = "1f0f41813208964bffb58c78e93d4c07a0144fbf:data/all_seasonal_data.csv"


def save_official_predictions(output, scored, comparison):
    source = pd.read_csv(
        BytesIO(subprocess.check_output(["git", "show", OFFICIAL_SOURCE])),
        usecols=[*MATCH_KEY, "round", "xP"],
    )
    original = source.loc[source["season"].eq(TEST_SEASON)].drop_duplicates()
    by_week = original[["season", "element", "round", "xP"]].drop_duplicates()
    shifted = by_week.assign(gw=by_week["round"] + 1).rename(
        columns={"round": "ep_next_source_gw", "xP": "ep_next_shifted"}
    )
    result = scored[[*MATCH_KEY, "gw", "total_points"]].merge(
        original[[*MATCH_KEY, "xP"]].rename(columns={"xP": "xp_raw"}),
        on=MATCH_KEY, validate="one_to_one", how="left",
    ).merge(shifted, on=["season", "element", "gw"], validate="many_to_one", how="left")
    result["comparable"] = (
        result["gw"].isin(comparison["meta"]["valid_ep_target_gws"])
        & result["ep_next_shifted"].notna()
    )
    fair = result.loc[result["comparable"]]
    error = fair["ep_next_shifted"] - fair["total_points"]
    expected = comparison["scopes"]["fair_10gw"]["models"]["FPL_ep_next"]
    if (
        len(fair) != expected["n"]
        or round(error.abs().mean(), 4) != expected["mae"]
        or round(error.pow(2).mean() ** 0.5, 4) != expected["rmse"]
    ):
        raise ValueError("The original per-player FPL comparison could not be reproduced")
    result.to_csv(output / "official-predictions.csv.gz", index=False, compression="gzip")


def archive_evaluation():
    if DESTINATION.exists():
        raise FileExistsError(f"Evaluation is already archived at {DESTINATION}")
    events = PlayerEventModel.load()
    ensemble = EnsembleXptsModel.load()
    if ensemble.artifact["upstream_event_model"] != events.artifact["model_version"]:
        raise ValueError("Evaluation requires the original matching model pair")

    with engine.connect() as conn, conn.begin():
        raw = load_matches(conn)
        data, decomposed, _, _ = _prepare_dataset(conn, events, max_season=TEST_SEASON)
        names = pd.read_sql(
            text("SELECT season, element, display_name FROM player_seasons WHERE season = :season"),
            conn,
            params={"season": TEST_SEASON},
        )
        official = pd.read_sql(
            text("SELECT * FROM deadline_snapshots WHERE season = :season"),
            conn,
            params={"season": TEST_SEASON},
        )
    sample = data.loc[data["season"].eq(TEST_SEASON)]
    components = decomposed.loc[sample.index]
    predictions = ensemble.predict(sample, components)
    context = [
        "gw", "position", "team_name", "opponent_name", "player_value", "minutes",
        "total_points",
    ]
    scored = sample[[*MATCH_KEY, *context, "is_haul_5", "is_haul_8", "is_haul"]].join(
        components[list(COMPONENTS)].add_prefix("m2_")
    ).join(predictions)
    scored["error_m5"] = scored["xpts_ensemble"] - scored["total_points"]
    scored = scored.merge(names, on=["season", "element"], how="left", validate="many_to_one")
    if len(scored) != 29_747 or set(scored["gw"]) != set(range(1, 39)):
        raise ValueError("The replay does not contain the original 29,747 rows and 38 gameweeks")
    if scored.duplicated(MATCH_KEY).any() or scored["display_name"].isna().any():
        raise ValueError("Evaluation keys and player names must be complete")

    metrics = {
        column: compute_regression_metrics(scored, column)
        for column in ("xpts_m2", "xpts_m3", "xpts_m4", "xpts_ensemble")
    }
    for suffix, label in (("5", "is_haul_5"), ("8", "is_haul_8"), ("10", "is_haul")):
        metrics[f"haul_{suffix}"] = compute_haul_metrics(scored, f"p_haul_{suffix}", label)
    overall = metrics["xpts_ensemble"]["overall"]
    if round(overall["mae"], 4) != 0.9943 or round(overall["rmse"], 4) != 1.9112:
        raise ValueError(f"Replay metrics differ from the original evaluation: {overall}")
    metrics["m5_by_position"] = {
        position: {"n": len(rows), "mae": float(rows["error_m5"].abs().mean()),
                   "rmse": float(rows["error_m5"].pow(2).mean() ** 0.5)}
        for position, rows in scored.groupby("position")
    }
    metrics["m5_by_gw"] = {
        str(gw): {"n": len(rows), "mae": float(rows["error_m5"].abs().mean()),
                  "rmse": float(rows["error_m5"].pow(2).mean() ** 0.5)}
        for gw, rows in scored.groupby("gw")
    }

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DESTINATION.parent) as temporary:
        output = Path(temporary) / DESTINATION.name
        output.mkdir()
        reports = Path("docs/ml-reports")
        comparison_path = reports / "2025-26-eval-data.json"
        if comparison_path.exists():
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            valid_gws = comparison["meta"]["valid_ep_target_gws"]
            scored["ep_next_comparable_gw"] = scored["gw"].isin(valid_gws)
            shutil.copyfile(comparison_path, output / "official-comparison.json")
            save_official_predictions(output, scored, comparison)
        for name, frame in (
            ("matches", raw.loc[raw["season"].eq(TEST_SEASON)]),
            ("model-inputs", sample),
            ("predictions", scored),
            ("deadline-snapshots", official),
        ):
            frame.to_csv(output / f"{name}.csv.gz", index=False, compression="gzip")
        if comparison_path.exists():
            for name in ("2025-26-model-vs-ep-next.html", "2025-26-haul-correlation.html"):
                if (reports / name).exists():
                    shutil.copyfile(reports / name, output / name)
        for path in (DEFAULT_MODEL_PATH, DEFAULT_ENSEMBLE_PATH):
            with path.open("rb") as source, gzip.open(output / (path.name + ".gz"), "wb") as dest:
                shutil.copyfileobj(source, dest)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        manifest = {
            "archived_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "models": [events.artifact["model_version"], ensemble.artifact["model_version"]],
            "versions": ensemble.artifact["versions"],
            "rows": len(scored),
            "gameweeks": int(scored["gw"].nunique()),
            "fixture_count": int(scored["fixture"].nunique()),
            "deadline_snapshot_rows": len(official),
            "official_prediction_source": OFFICIAL_SOURCE if comparison_path.exists() else None,
            "sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()
            },
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        output.rename(DESTINATION)
    print(f"Archived {len(scored):,} rows to {DESTINATION}")


if __name__ == "__main__":
    archive_evaluation()
