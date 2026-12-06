"""Train or evaluate the FPL player-fixture minutes model from MySQL."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

from app.ml.features import BASE_FEATURE_COLUMNS, RESULT_DELAY, load_feature_splits
from app.ml.minutes import (
    LABEL_COLUMNS,
    PROBABILITY_COLUMNS,
    compose_probabilities,
    minute_labels,
    position_priors,
    rolling_baseline,
)
from app.ml.minutes_model import (
    DEFAULT_MODEL_PATH,
    MODEL_SCHEMA,
    MinutesModel,
    apply_calibration,
    model_inputs,
)
from app.ml_data.schema import MATCH_KEY

TRAIN_STARTS = ("2020-21", "2022-23")
VALIDATION_SEASON = "2024-25"
TEST_SEASON = "2025-26"
VALIDATION_GWS = ((1, 12), (13, 24), (25, 38))
SEED = 42
MAX_ROUNDS = 600
STOPPING_ROUNDS = 35
LOG_LOSS_EPSILON = 1e-6
TREE_SETTINGS = (
    {"num_leaves": 15, "min_data_in_leaf": 200},
    {"num_leaves": 31, "min_data_in_leaf": 100},
)
PARAMETERS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "feature_fraction": 0.85,
    "lambda_l2": 2.0,
    "deterministic": True,
    "force_col_wise": True,
    "seed": SEED,
    "verbosity": -1,
}
METHODS = ("raw", "isotonic", "baseline")


def validation_blocks(validation):
    blocks = [
        validation.loc[validation["gw"].between(first, last)]
        for first, last in VALIDATION_GWS
    ]
    if any(block.empty for block in blocks):
        raise ValueError("Each minutes validation block needs labelled fixtures")
    early, calibration, selection = blocks
    early = early.loc[
        early["kickoff_time"] + RESULT_DELAY < calibration["feature_cutoff"].min()
    ]
    calibration = calibration.loc[
        calibration["kickoff_time"] + RESULT_DELAY < selection["feature_cutoff"].min()
    ]
    if early.empty or calibration.empty:
        raise ValueError("No results available before a later validation block")
    return early, calibration, selection


def _binary_scores(labels, probabilities):
    return {
        "log_loss": log_loss(
            labels,
            probabilities.clip(LOG_LOSS_EPSILON, 1 - LOG_LOSS_EPSILON),
            labels=[0, 1],
        ),
        "brier": brier_score_loss(labels, probabilities),
    }


def scores(labels, probabilities):
    return {
        probability: _binary_scores(labels[label], probabilities[probability])
        for label, probability in zip(LABEL_COLUMNS, PROBABILITY_COLUMNS, strict=True)
    }


def _fit_head(name, train, early, calibration, selection, params):
    if name == "played_60":
        train, early, calibration = (
            rows.loc[rows["played"]] for rows in (train, early, calibration)
        )
    fit = lgb.Dataset(model_inputs(train, BASE_FEATURE_COLUMNS), label=train[name])
    stop = lgb.Dataset(
        model_inputs(early, BASE_FEATURE_COLUMNS), label=early[name], reference=fit
    )
    booster = lgb.train(
        params,
        fit,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[stop],
        callbacks=[lgb.early_stopping(STOPPING_ROUNDS, verbose=False)],
    )
    raw_calibration = booster.predict(model_inputs(calibration, BASE_FEATURE_COLUMNS))
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(
        raw_calibration, calibration[name]
    )
    mapping = {
        "input": isotonic.X_thresholds_.tolist(),
        "output": isotonic.y_thresholds_.tolist(),
    }
    raw = booster.predict(model_inputs(selection, BASE_FEATURE_COLUMNS))
    predictions = {
        "raw": pd.Series(raw, index=selection.index),
        "isotonic": pd.Series(apply_calibration(raw, mapping), index=selection.index),
    }
    return booster, mapping, predictions


def _fit_candidate(train, early, calibration, selection, baseline, params):
    labels = selection[LABEL_COLUMNS]
    fitted = {
        name: _fit_head(name, train, early, calibration, selection, params)
        for name in LABEL_COLUMNS
    }
    _, _, play = fitted["played"]
    _, _, duration = fitted["played_60"]
    play["baseline"] = baseline["p_play"]
    duration["baseline"] = baseline["p_60"].div(baseline["p_play"]).fillna(0)
    comparisons = []
    for play_method, duration_method in itertools.product(METHODS, repeat=2):
        predicted = compose_probabilities(play[play_method], duration[duration_method])
        comparisons.append(
            {
                "methods": dict(
                    zip(LABEL_COLUMNS, (play_method, duration_method), strict=True)
                ),
                "scores": scores(labels, predicted),
            }
        )
    return fitted, comparisons


def _selection_key(comparison):
    result = comparison["scores"].values()
    return sum(score["log_loss"] for score in result), sum(
        score["brier"] for score in result
    )


def _fingerprint(rows):
    columns = [
        *MATCH_KEY,
        "gw",
        "feature_cutoff",
        *BASE_FEATURE_COLUMNS,
        *LABEL_COLUMNS,
    ]
    hashes = pd.util.hash_pandas_object(
        rows[columns].sort_values(MATCH_KEY), index=False
    )
    return hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()


def train_model(splits, threads):
    train = splits["train"].join(minute_labels(splits["train"]), how="inner")
    validation = splits["validation"].join(
        minute_labels(splits["validation"]), how="inner"
    )
    early, calibration, selection = validation_blocks(validation)
    train = train.loc[
        train["kickoff_time"] + RESULT_DELAY < early["feature_cutoff"].min()
    ]
    priors = position_priors(train, train[LABEL_COLUMNS])
    baseline = rolling_baseline(selection, priors)
    baseline_scores = scores(selection[LABEL_COLUMNS], baseline)
    best = None
    experiments = []
    for start, settings in itertools.product(TRAIN_STARTS, TREE_SETTINGS):
        sample = train.loc[train["season"].ge(start)]
        params = {**PARAMETERS, **settings, "num_threads": threads}
        print(
            f"Training from {start}, {len(sample):,} rows, {settings}",
            file=sys.stderr,
            flush=True,
        )
        fitted, candidates = _fit_candidate(
            sample, early, calibration, selection, baseline, params
        )
        experiment = {
            "first_season": start,
            "settings": settings,
            "rows": len(sample),
            "train_sha256": _fingerprint(sample),
            "iterations": {
                name: head[0].best_iteration for name, head in fitted.items()
            },
            "comparisons": candidates,
        }
        experiments.append(experiment)
        eligible = [
            candidate
            for candidate in candidates
            if all(
                candidate["scores"][p]["log_loss"]
                <= baseline_scores[p]["log_loss"] + 1e-12
                for p in PROBABILITY_COLUMNS
            )
        ]
        selected = min(eligible, key=_selection_key)
        if best is None or _selection_key(selected) < _selection_key(best["selection"]):
            heads = {}
            for name, method in selected["methods"].items():
                booster, mapping, _ = fitted[name]
                heads[name] = {"method": method}
                if method != "baseline":
                    heads[name].update(
                        {
                            "booster": booster.model_to_string(),
                            "calibration": mapping if method == "isotonic" else None,
                        }
                    )
            best = {
                "schema": MODEL_SCHEMA,
                "features": list(BASE_FEATURE_COLUMNS),
                "heads": heads,
                "priors": priors.to_dict(orient="index"),
                "parameters": params,
                "first_season": start,
                "selection": selected,
            }
    best["training"] = {
        "validation_season": VALIDATION_SEASON,
        "test_season": TEST_SEASON,
        "validation_gws": VALIDATION_GWS,
        "validation_blocks": [
            {"rows": len(block), "sha256": _fingerprint(block)}
            for block in (early, calibration, selection)
        ],
        "baseline": baseline_scores,
        "experiments": experiments,
        "versions": {
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
        },
    }
    best["model_version"] = (
        "minutes-"
        + hashlib.sha256(json.dumps(best, sort_keys=True).encode()).hexdigest()[:16]
    )
    return best


def evaluate_model(model, test):
    labels = minute_labels(test)
    rows = test.loc[labels.index]
    predicted = model.predict(rows)
    baseline = rolling_baseline(rows, model.priors)
    groups = {
        "overall": rows.index,
        "gw_1_to_5": rows.index[rows["gw"].le(5)],
        "fewer_than_three_previous_fixtures": rows.index[rows["prior_matches_6"].lt(3)],
        **{
            name: group.index for name, group in rows.groupby("position", observed=True)
        },
    }
    return {
        "model_version": model.artifact["model_version"],
        "test_season": TEST_SEASON,
        "test_sha256": _fingerprint(rows.join(labels)),
        "groups": {
            name: {
                "rows": len(index),
                "model": scores(labels.loc[index], predicted.loc[index]),
                "baseline": scores(labels.loc[index], baseline.loc[index]),
            }
            for name, index in groups.items()
            if len(index)
        },
        "calibration": {
            probability: _calibration_bins(labels[label], predicted[probability])
            for label, probability in zip(
                LABEL_COLUMNS, PROBABILITY_COLUMNS, strict=True
            )
        },
    }


def _calibration_bins(labels, probabilities):
    bins = pd.cut(probabilities, bins=np.linspace(0, 1, 11), include_lowest=True)
    grouped = pd.DataFrame({"observed": labels, "predicted": probabilities}).groupby(
        bins, observed=True
    )
    means = grouped.mean().assign(rows=grouped.size())
    return means.reset_index(drop=True).to_dict(orient="records")


def _save_artifact(path, artifact):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as file:
        temporary_path = Path(file.name)
    try:
        temporary_path.write_text(
            json.dumps(artifact, allow_nan=False), encoding="utf-8"
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate-test"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    model = MinutesModel.load(args.model) if args.action == "evaluate-test" else None
    splits = load_feature_splits(
        validation_season=VALIDATION_SEASON, test_season=TEST_SEASON
    )
    if model is None:
        artifact = train_model(splits, args.threads)
        _save_artifact(args.model, artifact)
        result = {
            key: artifact[key] for key in ("model_version", "first_season", "selection")
        }
        result["path"] = str(args.model)
    else:
        result = evaluate_model(model, splits["test"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
