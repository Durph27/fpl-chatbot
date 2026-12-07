"""Refit the validated model configuration on the completed FPL archive."""

import gzip
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from app.ml.artifacts import save_model_artifact
from app.ml.event_context import BLOCK_GAMEWEEKS, before_cutoff, replay_context
from app.ml.event_data import COUNTS, EVENTS, build_event_rows
from app.ml.expected_points import project_fixture_points, rare_event_rates
from app.ml.features import PLAYER_POSITIONS, week_cutoffs
from app.ml.minutes_model import model_inputs
from app.ml.optimize_xpts import (
    COMMON_LGB_PARAMS,
    EPSILON,
    HAUL_THRESHOLD,
    MIN_RETURN_THRESHOLD,
    RETURN_THRESHOLD,
    EnsembleXptsModel,
    add_hurdle_features,
)
from app.ml.player_events import PlayerEventModel, event_labels, fit_baseline
from app.ml.team_data import build_team_features, load_fixture_archive
from app.ml.train_player_events import EVENT_ROUNDS, fit_event_booster
from app.ml.xpts import completed_at
from app.ml_data.dataset import load_matches
from app.ml_data.schema import MATCH_KEY, season_lock

PRODUCTION_PATH = Path("data/ml-models/production.json")
BASELINE_PATH = Path("docs/model-evaluation/2025-26")
TRAINING_SCHEMA = 1
RETURN_HEADS = {
    "haul_5": ("is_haul_5", MIN_RETURN_THRESHOLD),
    "haul_8": ("is_haul_8", RETURN_THRESHOLD),
    "haul": ("is_haul", HAUL_THRESHOLD),
}


def load_production(path=PRODUCTION_PATH):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _version(prefix, artifact):
    digest = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()
    return f"{prefix}-{digest[:16]}"


def _training_fingerprint(matches, fixtures, deadlines, snapshots, baseline_versions):
    digest = hashlib.sha256(json.dumps([TRAINING_SCHEMA, *baseline_versions]).encode())
    for frame, order in (
        (matches, MATCH_KEY),
        (fixtures, ["season", "fixture"]),
        (week_cutoffs(matches, deadlines, snapshots), ["season", "gw"]),
    ):
        ordered = frame.sort_values(order).sort_index(axis=1)
        digest.update(json.dumps(list(ordered.columns)).encode())
        digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def _empty_event_prior(event):
    if event in COUNTS:
        return {"overall": 1e-6, "positions": {}}
    return {"overall": [1.0, 0.0, 0.0, 0.0] if event == "bonus" else [1.0, 0.0]}


def _refit_events(rows, baseline):
    states = {}
    for event in EVENTS:
        eligible = event_labels(rows, event)
        played = eligible.loc[eligible["minutes"].gt(0)]
        original = baseline["events"][event]
        prior = fit_baseline(played, event) if len(played) else _empty_event_prior(event)
        state = {"method": "baseline", "prior": prior, "training_rows": len(played)}
        if original["method"] == "lightgbm" and len(played) >= 500 and played[event].nunique() > 1:
            rounds = original["best_iteration"] or EVENT_ROUNDS
            model = fit_event_booster(played, event, original["settings"], rounds)
            state.update(method="lightgbm", booster=model.model_to_string(), rounds=rounds)
        states[event] = state
    artifact = {"schema": baseline["schema"], "events": states}
    artifact["model_version"] = _version("player-events-production", artifact)
    return PlayerEventModel(artifact)


def _out_of_fold_m2(history, context, baseline):
    scores = []
    blocks = (context["gw"] - 1) // BLOCK_GAMEWEEKS
    for (_, _), targets in context.groupby(["season", blocks], sort=True):
        train = before_cutoff(context, targets["feature_cutoff"].min())
        events = _refit_events(train, baseline)
        scores.append(
            project_fixture_points(
                targets, events.predict(targets), rare_event_rates(targets, history)
            )["xpts_raw"]
        )
    return pd.concat(scores).reindex(context.index)


def _fit_head(rows, config, label):
    params = {**COMMON_LGB_PARAMS, **config["settings"]}
    params["objective"] = config.get("objective", "binary")
    if params["objective"] == "huber":
        params["alpha"] = 2.0
    data = lgb.Dataset(model_inputs(rows, config["features"]), label=rows[label])
    return lgb.train(params, data, num_boost_round=config["best_iteration"])


def _calibrate_head(rows, config, label):
    probabilities, labels = [], []
    blocks = (rows["gw"] - 1) // BLOCK_GAMEWEEKS
    for (_, _), targets in rows.groupby(["season", blocks], sort=True):
        train = before_cutoff(rows, targets["feature_cutoff"].min())
        if len(train) < 500 or train[label].nunique() < 2:
            continue
        booster = _fit_head(train, config, label)
        probabilities.extend(
            booster.predict(model_inputs(targets, config["features"]), num_threads=4)
        )
        labels.extend(targets[label])
    if len(set(labels)) < 2:
        raise ValueError(f"Not enough chronological labels to calibrate {label}")
    fitted = IsotonicRegression(out_of_bounds="clip").fit(probabilities, labels)
    return {"input": fitted.X_thresholds_.tolist(), "output": fitted.y_thresholds_.tolist()}


def _head_state(booster, config, rows, **metadata):
    return {
        "features": config["features"],
        "booster": booster.model_to_string(),
        "training_rows": len(rows),
        **metadata,
    }


def _refit_ensemble(context, events, baseline):
    artifact = {
        "schema": baseline["schema"],
        "upstream_event_model": events.artifact["model_version"],
        "ensemble": {"weights": baseline["ensemble"]["weights"]},
    }
    base = context.loc[context["base_points"].notna()]
    direct = baseline["m3_direct"]
    model = _fit_head(base, direct, "base_points")
    artifact["m3_direct"] = _head_state(model, direct, base)
    played = add_hurdle_features(base.loc[base["minutes"].gt(0)])
    hurdle = baseline["m4_hurdle"]
    model = _fit_head(played, hurdle, "base_points")
    artifact["m4_hurdle"] = _head_state(model, hurdle, played)
    for name, (label, threshold) in RETURN_HEADS.items():
        rows = context.assign(**{label: context["total_points"].ge(threshold).astype(int)})
        config = baseline[name]
        calibration = (
            _calibrate_head(rows, config, label)
            if config["calibration_mode"] == "isotonic"
            else None
        )
        booster = _fit_head(rows, config, label)
        artifact[name] = _head_state(booster, config, rows, calibration=calibration)
    artifact["model_version"] = _version("xpts-production", artifact)
    return EnsembleXptsModel(artifact)


def _baseline_models():
    artifacts = []
    for name in ("player-events.json.gz", "xpts-ensemble.json.gz"):
        with gzip.open(BASELINE_PATH / name, "rt", encoding="utf-8") as file:
            artifacts.append(json.load(file))
    return artifacts


def refresh_production(path=PRODUCTION_PATH):
    event_baseline, ensemble_baseline = _baseline_models()
    versions = [event_baseline["model_version"], ensemble_baseline["model_version"]]
    as_of = pd.Timestamp.now(tz="UTC").tz_localize(None)
    with season_lock("production") as conn:
        matches = completed_at(load_matches(conn), as_of)
        matches = matches.loc[matches["position"].isin([*PLAYER_POSITIONS, "GKP"])]
        fixtures, deadlines, snapshots = load_fixture_archive(conn)
        fixtures = completed_at(fixtures, as_of)
        conn.commit()
        if matches.empty:
            raise ValueError("The FPL archive has no eligible completed data")
        fingerprint = _training_fingerprint(matches, fixtures, deadlines, snapshots, versions)
        previous = load_production(path)
        if previous and previous["data_sha256"] == fingerprint:
            return previous, False

        print(f"Training FPL model on {len(matches):,} completed player-fixture rows", flush=True)
        history = build_event_rows(matches, deadlines, snapshots, include_rare=True)
        teams = build_team_features(fixtures, deadlines, snapshots)
        context = replay_context(history, teams)
        print("Replaying historical M2 predictions", flush=True)
        context["xpts_decomposed"] = _out_of_fold_m2(history, context, event_baseline)
        if not np.isfinite(context["xpts_decomposed"].to_numpy()).all():
            raise ValueError("Historical M2 predictions must cover the training dataset")

        print("Fitting final event, point and probability models", flush=True)
        events = _refit_events(context, event_baseline)
        ensemble = _refit_ensemble(context, events, ensemble_baseline)
        sample = context.tail(128)
        components = project_fixture_points(
            sample, events.predict(sample), rare_event_rates(sample, history)
        )
        predictions = ensemble.predict(sample, components)
        probabilities = predictions[["p_haul_5", "p_haul_8", "p_haul_10"]].to_numpy()
        if (
            not np.isfinite(predictions.to_numpy()).all()
            or not ((probabilities >= 0) & (probabilities <= 1)).all()
            or not (np.diff(probabilities, axis=1) <= EPSILON).all()
        ):
            raise ValueError("Production model failed its prediction checks")
        bundle = {
            "data_sha256": fingerprint,
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "data_through_utc": context["kickoff_time"].max().isoformat(),
            "rows_by_season": context["season"].value_counts().sort_index().to_dict(),
            "events": events.artifact,
            "ensemble": ensemble.artifact,
        }
        save_model_artifact(path, bundle)
        return bundle, True


if __name__ == "__main__":
    bundle, retrained = refresh_production()
    print(f"{bundle['ensemble']['model_version']} retrained={retrained}")
