"""Train, evaluate or run the team goals model against local FPL data."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_poisson_deviance,
)

from app.db import engine
from app.ml.artifacts import save_model_artifact
from app.ml.features import FIRST_TRAINING_SEASON, RESULT_DELAY
from app.ml.team_baselines import PRIOR_FIXTURES, league_rates
from app.ml.team_data import (
    FIXTURE_KEY,
    build_team_features,
    load_fixture_archive,
    upcoming_team_features,
)
from app.ml.team_model import (
    BASELINES,
    DEFAULT_MODEL_PATH,
    MODEL_SCHEMA,
    TeamGoalsModel,
    fixture_predictions,
    poisson_inputs,
)
from app.ml_data.dataset import split_by_season

VALIDATION_SEASON = "2024-25"
TEST_SEASON = "2025-26"
L2_STRENGTHS = (0.005, 0.02, 0.08, 0.20, 0.50)
RECENCY_DECAYS = (1.0, 0.75)
DEVIANCE_TOLERANCE = 0.005
MAX_ITER = 1000


def align_forecasts(rows, goals):
    forecasts = fixture_predictions(rows, goals)
    context = rows.merge(
        forecasts.drop(columns="gw"), on=FIXTURE_KEY, validate="many_to_one"
    )
    return context.assign(
        expected_goals=np.where(
            context["was_home"], context["lambda_home"], context["lambda_away"]
        ),
        p_clean_sheet=np.where(
            context["was_home"], context["p_cs_home"], context["p_cs_away"]
        ),
        clean_sheet=context["goals_against"].eq(0),
    )


def scores(predicted):
    goals, expected = predicted["goals_for"], predicted["expected_goals"]
    clean_sheet, probability = predicted["clean_sheet"], predicted["p_clean_sheet"]
    return {
        "poisson_deviance": mean_poisson_deviance(goals, expected),
        "goals_mae": mean_absolute_error(goals, expected),
        "clean_sheet_brier": brier_score_loss(clean_sheet, probability),
        "clean_sheet_log_loss": log_loss(clean_sheet, probability, labels=[0, 1]),
    }


def _fingerprint(rows):
    hashes = pd.util.hash_pandas_object(
        rows.sort_values([*FIXTURE_KEY, "was_home"]), index=False
    )
    return hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()


def _season_weights(train, recency_decay):
    if recency_decay == 1.0:
        return None
    seasons = sorted(train["season"].unique())
    max_idx = len(seasons) - 1
    weights = {season: recency_decay ** (max_idx - idx) for idx, season in enumerate(seasons)}
    return train["season"].map(weights).to_numpy(dtype=float)


def fit_poisson(
    train, rates, clubs, recent_form, alpha, *, newly_promoted=False, recency_decay=1.0
):
    inputs = poisson_inputs(
        train, rates, clubs, recent_form=recent_form, newly_promoted=newly_promoted
    )
    model = PoissonRegressor(alpha=alpha, max_iter=MAX_ITER, tol=1e-8)
    model.fit(inputs, train["goals_for"], sample_weight=_season_weights(train, recency_decay))
    return {
        "method": "poisson_form" if recent_form else "poisson_strength",
        "recent_form": recent_form,
        "newly_promoted": newly_promoted,
        "recency_decay": recency_decay,
        "alpha": alpha,
        "iterations": int(model.n_iter_),
        "intercept": float(model.intercept_),
        "coefficients": dict(zip(inputs.columns, model.coef_.tolist(), strict=True)),
    }


def train_model(train, validation):
    if validation.empty:
        raise ValueError("No team model validation fixtures")
    train = train.loc[
        train["kickoff_time"] + RESULT_DELAY < validation["feature_cutoff"].min()
    ]
    if train.empty:
        raise ValueError("No completed training fixtures before validation")
    rates = league_rates(train)
    clubs = sorted(train["team_name"].unique().tolist())
    artifact = {"schema": MODEL_SCHEMA, "league_rates": rates, "clubs": clubs}
    candidates = [
        *({"method": method} for method in BASELINES),
        *(
            fit_poisson(
                train,
                rates,
                clubs,
                recent_form,
                alpha,
                newly_promoted=newly_promoted,
                recency_decay=recency_decay,
            )
            for recent_form, newly_promoted, recency_decay, alpha in itertools.product(
                (False, True), (False, True), RECENCY_DECAYS, L2_STRENGTHS
            )
        ),
    ]
    for candidate in candidates:
        model = TeamGoalsModel({**artifact, "selected": candidate})
        candidate["validation"] = scores(
            align_forecasts(validation, model.expected_goals(validation))
        )
    best_deviance = min(
        candidate["validation"]["poisson_deviance"] for candidate in candidates
    )
    close = [
        candidate
        for candidate in candidates
        if candidate["validation"]["poisson_deviance"]
        <= best_deviance * (1 + DEVIANCE_TOLERANCE)
    ]
    artifact["selected"] = min(
        close,
        key=lambda candidate: (
            candidate["validation"]["clean_sheet_brier"],
            candidate["validation"]["poisson_deviance"],
        ),
    )
    artifact["training"] = {
        "first_season": FIRST_TRAINING_SEASON,
        "validation_season": VALIDATION_SEASON,
        "test_season": TEST_SEASON,
        "train_fixtures": len(train) // 2,
        "validation_fixtures": len(validation) // 2,
        "train_sha256": _fingerprint(train),
        "validation_sha256": _fingerprint(validation),
        "validation_deadlines": validation.drop_duplicates(["season", "gw"])[
            "deadline_source"
        ]
        .value_counts()
        .to_dict(),
        "form_prior_fixtures": PRIOR_FIXTURES,
        "deviance_tolerance": DEVIANCE_TOLERANCE,
        "candidates": [
            {key: value for key, value in candidate.items() if key != "coefficients"}
            for candidate in candidates
        ],
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
        },
    }
    artifact["model_version"] = (
        "team-goals-"
        + hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()[:16]
    )
    return artifact


def _clean_sheet_calibration(predicted):
    bins = pd.cut(
        predicted["p_clean_sheet"], bins=np.linspace(0, 1, 11), include_lowest=True
    )
    grouped = predicted.groupby(bins, observed=True)
    return (
        grouped.agg(
            rows=("clean_sheet", "size"),
            predicted=("p_clean_sheet", "mean"),
            observed=("clean_sheet", "mean"),
        )
        .reset_index(drop=True)
        .to_dict(orient="records")
    )


def evaluate_model(model, test, previous_clubs):
    if test.empty:
        raise ValueError("No team model test fixtures")
    models = {
        "model": model,
        **{
            method: TeamGoalsModel({**model.artifact, "selected": {"method": method}})
            for method in BASELINES
        },
    }
    predictions = {
        name: align_forecasts(test, option.expected_goals(test))
        for name, option in models.items()
    }
    groups = {
        "overall": np.ones(len(test), dtype=bool),
        "home": test["was_home"].to_numpy(),
        "away": ~test["was_home"].to_numpy(),
        "gw_1_to_5": test["gw"].le(5).to_numpy(),
        "newly_promoted": ~test["team_name"].isin(previous_clubs).to_numpy(),
    }
    return {
        "model_version": model.artifact["model_version"],
        "test_season": TEST_SEASON,
        "test_sha256": _fingerprint(test),
        "test_deadlines": test.drop_duplicates(["season", "gw"])["deadline_source"]
        .value_counts()
        .to_dict(),
        "actual_goals": float(test["goals_for"].mean()),
        "predicted_goals": float(predictions["model"]["expected_goals"].mean()),
        "groups": {
            name: {
                "team_rows": int(mask.sum()),
                "fixtures": len(test.loc[mask, FIXTURE_KEY].drop_duplicates()),
                **{
                    method: scores(rows.loc[mask])
                    for method, rows in predictions.items()
                },
            }
            for name, mask in groups.items()
            if mask.any()
        },
        "clean_sheet_calibration": _clean_sheet_calibration(predictions["model"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate-test", "predict"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--gw", type=int, help="Select a future Gameweek for predict")
    parser.add_argument("--as-of", help="UTC reference time for predict in ISO 8601")
    args = parser.parse_args()
    if args.action != "predict" and (args.gw is not None or args.as_of is not None):
        parser.error("--gw and --as-of apply only to predict")
    with engine.connect() as conn:
        if args.action == "predict":
            model = TeamGoalsModel.load(args.model)
            as_of = (
                pd.to_datetime(args.as_of, utc=True)
                if args.as_of
                else pd.Timestamp.now(tz="UTC")
            )
            rows, coverage = upcoming_team_features(
                conn, as_of.tz_convert(None), args.gw
            )
            result = {
                "model_version": model.artifact["model_version"],
                "as_of": as_of.isoformat(),
                **coverage,
                "predictions": model.predict(rows).to_dict(orient="records"),
            }
        else:
            archive = load_fixture_archive(conn)
            splits = split_by_season(
                build_team_features(*archive), VALIDATION_SEASON, TEST_SEASON
            )
            if args.action == "train":
                artifact = train_model(splits["train"], splits["validation"])
                save_model_artifact(args.model, artifact)
                result = {
                    "model_version": artifact["model_version"],
                    "path": str(args.model),
                    **{
                        key: value
                        for key, value in artifact["selected"].items()
                        if key != "coefficients"
                    },
                }
            else:
                model = TeamGoalsModel.load(args.model)
                result = evaluate_model(
                    model, splits["test"], splits["validation"]["team_name"].unique()
                )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
