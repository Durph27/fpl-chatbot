"""Train, score and run the five player-event models from MySQL."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_poisson_deviance,
)

from app.db import engine
from app.ml.artifacts import save_model_artifact
from app.ml.event_context import (
    BLOCK_GAMEWEEKS,
    MINUTES_ROUNDS,
    before_cutoff,
    replay_context,
    upstream_context,
)
from app.ml.event_data import COUNTS, EVENTS, live_event_rows, load_event_rows
from app.ml.features import PLAYER_POSITIONS, RESULT_DELAY, split_defcon_by_gameweek
from app.ml.player_events import (
    BONUS_OUTPUTS,
    COUNT_OUTPUTS,
    DEFAULT_MODEL_PATH,
    MODEL_SCHEMA,
    SAVE_THRESHOLDS,
    PlayerEventModel,
    event_inputs,
    event_labels,
    fit_baseline,
    predict_event,
)
from app.ml.team_data import build_team_features, load_fixture_archive
from app.ml_data.dataset import split_by_season
from app.ml_data.schema import MATCH_KEY

VALIDATION_SEASON = "2024-25"
TEST_SEASON = "2025-26"
TRAIN_STARTS = ("2020-21", "2022-23")
MAX_EVENT_ROUNDS = 600
STOPPING_ROUNDS = 35
EVENT_ROUNDS = 150
TREE_SETTINGS = (
    {"num_leaves": 15, "min_data_in_leaf": 150},
    {"num_leaves": 31, "min_data_in_leaf": 100},
)
MODEL_CONFIG = {
    "learning_rate": 0.05,
    "lambda_l2": 2.0,
    "feature_fraction": 0.85,
    "force_col_wise": True,
    "deterministic": True,
    "seed": 42,
    "num_threads": 4,
    "verbosity": -1,
}
EPSILON = 1e-7


def _event_dataset(rows, event):
    inputs = event_inputs(rows, event, rows["minutes"].ge(60))
    if event in COUNTS:
        exposure = rows["minutes"] / 90
        return inputs, rows[event] / exposure, exposure
    return inputs, rows[event].astype(int), None


def _event_params(event, tree_settings):
    params = {**MODEL_CONFIG, **tree_settings}
    if event in COUNTS:
        params.update(objective="poisson", metric="poisson")
    elif event == "is_defcon":
        params.update(objective="binary", metric="binary_logloss")
    else:
        params.update(objective="multiclass", metric="multi_logloss", num_class=4)
    return params


def fit_event_booster(played, event, tree_settings, rounds):
    inputs, target, weights = _event_dataset(played, event)
    return lgb.train(
        _event_params(event, tree_settings),
        lgb.Dataset(inputs, label=target, weight=weights),
        num_boost_round=rounds,
    )


def _fit_booster(played, event, tree_settings):
    latest_season = played["season"].max()
    early_gw = 25 if event == "is_defcon" else 31
    early = played.loc[played["season"].eq(latest_season) & played["gw"].ge(early_gw)]
    fit_rows = (
        played.loc[
            played["kickoff_time"].add(RESULT_DELAY).lt(early["feature_cutoff"].min())
            & (played["season"].lt(latest_season) | played["gw"].lt(early_gw))
        ]
        if not early.empty
        else played.iloc[:0]
    )
    if len(fit_rows) >= 500 and len(early) >= 100:
        x_fit, y_fit, w_fit = _event_dataset(fit_rows, event)
        x_val, y_val, w_val = _event_dataset(early, event)
        fit_ds = lgb.Dataset(x_fit, label=y_fit, weight=w_fit)
        val_ds = lgb.Dataset(x_val, label=y_val, weight=w_val, reference=fit_ds)
        return lgb.train(
            _event_params(event, tree_settings),
            fit_ds,
            num_boost_round=MAX_EVENT_ROUNDS,
            valid_sets=[val_ds],
            callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)],
        )
    return fit_event_booster(played, event, tree_settings, EVENT_ROUNDS)


def event_scores(rows, event, predicted):
    label = rows[event].astype(int)
    if event in COUNTS:
        expected = predicted[COUNT_OUTPUTS[event]]
        scores = {
            "poisson_deviance": mean_poisson_deviance(
                label, expected.clip(lower=EPSILON)
            ),
            "mae": mean_absolute_error(label, expected),
            "observed_total": int(label.sum()),
            "predicted_total": float(expected.sum()),
        }
        if event == "saves":
            for threshold in SAVE_THRESHOLDS:
                scores[f"brier_{threshold}_plus"] = brier_score_loss(
                    label.ge(threshold), predicted[f"p_saves_{threshold}_plus"]
                )
            scores["save_points_mae"] = mean_absolute_error(
                label // 3, predicted["expected_save_points"]
            )
        return scores
    if event == "is_defcon":
        probability = predicted["p_defcon"]
        return {
            "log_loss": log_loss(
                label, probability.clip(EPSILON, 1 - EPSILON), labels=[0, 1]
            ),
            "brier": brier_score_loss(label, probability),
        }
    probability = predicted[BONUS_OUTPUTS].clip(lower=EPSILON)
    probability = probability.div(probability.sum(axis=1), axis=0)
    return {
        "log_loss": log_loss(label, probability, labels=[0, 1, 2, 3]),
        "mae": mean_absolute_error(label, predicted["expected_bonus"]),
    }


def _fit_event(train, validation, event, starts):
    development = event_labels(
        before_cutoff(train, validation["feature_cutoff"].min()), event
    )
    validation = event_labels(validation, event)
    if validation.empty:
        raise ValueError(f"No validation labels for {event}")
    candidates = []
    best = None
    primary = "poisson_deviance" if event in COUNTS else "log_loss"
    for start in starts:
        sample = development.loc[
            development["season"].ge(start) & development["minutes"].gt(0)
        ]
        if sample.empty:
            raise ValueError(f"No played fixtures to train {event}")
        prior = fit_baseline(sample, event)
        base_state = {"method": "baseline", "first_season": start, "prior": prior}
        base_pred = predict_event(validation, event, base_state, None)
        base_scores = event_scores(validation, event, base_pred)
        base_summary = {
            **base_state,
            "train_appearances": len(sample),
            "train_positive": int(sample[event].gt(0).sum()),
            "validation_rows": len(validation),
            "validation_positive": int(validation[event].gt(0).sum()),
            "validation": base_scores,
        }
        candidates.append(
            {key: value for key, value in base_summary.items() if key != "prior"}
        )
        if best is None or base_scores[primary] < best["validation"][primary]:
            best = dict(base_summary)
        for settings in TREE_SETTINGS:
            print(
                f"Fitting {event} from {start} on {len(sample):,} appearances ({settings})",
                file=sys.stderr,
                flush=True,
            )
            booster = _fit_booster(sample, event, settings)
            state = {
                "method": "lightgbm",
                "first_season": start,
                "settings": settings,
                "best_iteration": int(booster.best_iteration),
                "prior": prior,
            }
            predicted = predict_event(validation, event, state, booster)
            scores = event_scores(validation, event, predicted)
            summary = {
                **state,
                "train_appearances": len(sample),
                "train_positive": int(sample[event].gt(0).sum()),
                "validation_rows": len(validation),
                "validation_positive": int(validation[event].gt(0).sum()),
                "validation": scores,
            }
            candidates.append(
                {key: value for key, value in summary.items() if key != "prior"}
            )
            if scores[primary] < best["validation"][primary]:
                best = {**summary, "booster": booster.model_to_string()}
    best["candidates"] = candidates
    return best


def _fingerprint(rows):
    values = pd.util.hash_pandas_object(rows.sort_values(MATCH_KEY), index=False)
    return hashlib.sha256(values.to_numpy().tobytes()).hexdigest()


def train_model(rows):
    standard = split_by_season(rows, VALIDATION_SEASON, TEST_SEASON)
    defcon = split_defcon_by_gameweek(rows)
    fitted = {}
    for event in EVENTS:
        splits, starts = (
            (defcon, ("2025-26",)) if event == "is_defcon" else (standard, TRAIN_STARTS)
        )
        fitted[event] = _fit_event(splits["train"], splits["validation"], event, starts)
    artifact = {
        "schema": MODEL_SCHEMA,
        "events": fitted,
        "event_config": MODEL_CONFIG,
        "event_rounds": EVENT_ROUNDS,
        "upstream": {
            "block_gameweeks": BLOCK_GAMEWEEKS,
            "fixed_minutes_rounds": MINUTES_ROUNDS,
        },
        "data_sha256": {
            **{key: _fingerprint(standard[key]) for key in ("train", "validation")},
            **{
                f"defcon_{key}": _fingerprint(defcon[key])
                for key in ("train", "validation")
            },
        },
        "versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
        },
    }
    artifact["model_version"] = (
        "player-events-"
        + hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:16]
    )
    return artifact


def evaluate_model(model, rows):
    standard = split_by_season(rows, VALIDATION_SEASON, TEST_SEASON)["test"]
    defcon = split_defcon_by_gameweek(rows)["test"]
    output = {}
    for event in EVENTS:
        labels = event_labels(defcon if event == "is_defcon" else standard, event)
        if labels.empty:
            raise ValueError(f"No test labels for {event}")
        state = model.artifact["events"][event]
        selected = predict_event(labels, event, state, model.boosters.get(event))
        baseline = predict_event(labels, event, state)
        groups = {
            "overall": labels.index,
            "gw_1_to_5": labels.index[labels["gw"].le(5)],
            **{
                position: labels.index[labels["position"].eq(position)]
                for position in PLAYER_POSITIONS
            },
        }
        output[event] = {
            "season": labels["season"].iat[0],
            "last_gw": int(labels["gw"].max()),
            "test_sha256": _fingerprint(labels),
            "groups": {
                name: {
                    "rows": len(index),
                    "positive": int(labels.loc[index, event].gt(0).sum()),
                    "model": event_scores(
                        labels.loc[index], event, selected.loc[index]
                    ),
                    "baseline": event_scores(
                        labels.loc[index], event, baseline.loc[index]
                    ),
                }
                for name, index in groups.items()
                if len(index)
            },
        }
        if event == "is_defcon":
            bins = pd.cut(
                selected["p_defcon"], bins=np.linspace(0, 1, 11), include_lowest=True
            )
            calibration = labels.assign(forecast=selected["p_defcon"]).groupby(
                bins, observed=True
            )
            output[event]["calibration"] = (
                calibration.agg(
                    rows=(event, "size"),
                    predicted=("forecast", "mean"),
                    observed=(event, "mean"),
                )
                .reset_index(drop=True)
                .to_dict(orient="records")
            )
    return {"model_version": model.artifact["model_version"], "events": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate-test", "predict"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--gw", type=int, help="Choose an open Gameweek for prediction")
    parser.add_argument(
        "--element", type=int, help="Return one FPL player ID for prediction"
    )
    parser.add_argument(
        "--fixture", type=int, help="Return one fixture ID for prediction"
    )
    args = parser.parse_args()
    if args.action != "predict" and any(
        value is not None for value in (args.gw, args.element, args.fixture)
    ):
        parser.error("--gw, --element and --fixture apply only to predict")
    with engine.connect() as conn:
        history = load_event_rows(conn)
        teams = build_team_features(*load_fixture_archive(conn))
        if args.action == "predict":
            now = pd.Timestamp.now(tz="UTC")
            players, upcoming, coverage = live_event_rows(
                conn, now.tz_convert(None), args.gw
            )
    if args.action == "predict":
        model = PlayerEventModel.load(args.model)
        rows = upstream_context(history, teams, players, upcoming)
        for column in ("element", "fixture"):
            value = getattr(args, column)
            if value is not None:
                rows = rows.loc[rows[column].eq(value)]
        predicted = model.predict(rows)
        result = {
            "model_version": model.artifact["model_version"],
            "as_of": now.isoformat(),
            **coverage,
            "forecast_gw": int(players["gw"].iat[0]),
            "fixtures": int(predicted["fixture"].nunique()),
            "players": int(predicted["element"].nunique()),
            "predictions": predicted.to_dict(orient="records"),
        }
    elif args.action == "train":
        # DefCon validation ends in 2025-26. Later rows are reserved for testing.
        rows = replay_context(history.loc[history["season"].le(TEST_SEASON)], teams)
        artifact = train_model(rows)
        save_model_artifact(args.model, artifact)
        result = {
            "model_version": artifact["model_version"],
            "path": str(args.model),
            "events": {
                name: {
                    key: state[key] for key in ("method", "first_season", "validation")
                }
                for name, state in artifact["events"].items()
            },
        }
    else:
        model = PlayerEventModel.load(args.model)
        rows = replay_context(history, teams)
        result = evaluate_model(model, rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
