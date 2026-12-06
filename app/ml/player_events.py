"""Baselines and conditional player-event forecasts for one fixture."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import poisson

from app.ml.event_data import COUNTS, EVENTS, UPSTREAM_COLUMNS
from app.ml.features import BASE_FEATURE_COLUMNS, FIRST_DEFCON_SEASON, PLAYER_POSITIONS
from app.ml.minutes_model import model_inputs
from app.ml_data.schema import MATCH_KEY

MODEL_SCHEMA = 1
DEFAULT_MODEL_PATH = Path("data/ml-models/player-events.json")
LONG_APPEARANCE = "plays_60_or_more"
POSITION_SHRINKAGE = 4
RATE_PRIOR_EXPOSURE = 4
COUNT_OUTPUTS = {
    "goals_scored": "expected_goals",
    "assists": "expected_fpl_assists",
    "saves": "expected_saves",
}
SAVE_THRESHOLDS = (3, 6, 9)
SAVE_OUTPUTS = [
    *(f"p_saves_{threshold}_plus" for threshold in SAVE_THRESHOLDS),
    "expected_save_points",
]
BONUS_OUTPUTS = [f"p_bonus_{points}" for points in range(4)]
COMMON_FEATURES = (*BASE_FEATURE_COLUMNS, *UPSTREAM_COLUMNS)


def event_scope(rows, event):
    if event == "saves":
        return rows["position"].eq("GK")
    if event == "is_defcon":
        return rows["position"].isin(("DEF", "MID", "FWD")) & rows["season"].ge(
            FIRST_DEFCON_SEASON
        )
    return rows["position"].isin(PLAYER_POSITIONS)


def event_labels(rows, event):
    minutes = rows["minutes"]
    values = rows[event]
    valid = event_scope(rows, event) & minutes.between(0, 90) & minutes.mod(1).eq(0)
    valid &= values.ge(0) & values.mod(1).eq(0)
    if event in ("bonus", "is_defcon"):
        valid &= values.le(3 if event == "bonus" else 1)
    invalid_zero = valid & minutes.eq(0) & values.gt(0)
    if invalid_zero.any():
        raise ValueError(f"Non-zero {event} on a zero-minute row")
    return rows.loc[valid]


def fit_baseline(played, event):
    """Estimate training-only position priors from actual appearances."""
    if event in COUNTS:
        exposure = played["minutes"] / 90
        overall = max(float(played[event].sum() / exposure.sum()), 1e-6)
        by_position = (
            played.assign(exposure=exposure)
            .groupby("position")[[event, "exposure"]]
            .sum()
        )
        rates = (by_position[event] + RATE_PRIOR_EXPOSURE * overall) / (
            by_position["exposure"] + RATE_PRIOR_EXPOSURE
        )
        return {"overall": overall, "positions": rates.to_dict()}

    classes = np.arange(4 if event == "bonus" else 2)
    totals = (
        played[event]
        .value_counts()
        .reindex(classes, fill_value=0)
        .to_numpy(dtype=float)
    )
    overall = (totals + 1) / (totals.sum() + len(classes))
    priors = {"overall": overall.tolist()}
    for (position, long), group in played.groupby(
        ["position", played["minutes"].ge(60)]
    ):
        values = (
            group[event]
            .value_counts()
            .reindex(classes, fill_value=0)
            .to_numpy(dtype=float)
        )
        priors[f"{position}:{int(long)}"] = (
            (values + POSITION_SHRINKAGE * overall)
            / (values.sum() + POSITION_SHRINKAGE)
        ).tolist()
    return priors


def event_inputs(rows, event, long=None):
    if event in COUNTS:
        columns = (*COMMON_FEATURES, f"{event}_sum", f"{event}_exposure")
    elif event == "bonus":
        columns = (*COMMON_FEATURES, *(f"bonus_{value}_count" for value in range(4)))
    else:
        columns = (
            *COMMON_FEATURES,
            "is_defcon_0_count",
            "is_defcon_1_count",
            "defcon_rate_10",
        )
    features = model_inputs(rows, columns)
    if event not in COUNTS:
        features[LONG_APPEARANCE] = np.asarray(long, dtype=int)
    return features


def _conditional_prediction(rows, event, state, booster, long):
    if booster is not None:
        return booster.predict(
            event_inputs(rows, event, np.full(len(rows), long)),
            validate_features=True,
            num_threads=4,
        )
    prior = state["prior"]
    if event in COUNTS:
        rate = rows["position"].map(prior["positions"]).fillna(prior["overall"])
        return (
            (rows[f"{event}_sum"] + RATE_PRIOR_EXPOSURE * rate)
            / (rows[f"{event}_exposure"] + RATE_PRIOR_EXPOSURE)
        ).to_numpy()
    classes = range(4 if event == "bonus" else 2)
    distribution = np.array(
        [
            prior.get(f"{position}:{int(long)}", prior["overall"])
            for position in rows["position"]
        ]
    )
    history = rows[[f"{event}_{value}_count" for value in classes]].to_numpy()
    counts = history + POSITION_SHRINKAGE * distribution
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    return probabilities if event == "bonus" else probabilities[:, 1]


def _save_probabilities(short_rate, long_rate, p_short, p_long):
    result = {}
    for threshold in SAVE_THRESHOLDS:
        result[f"p_saves_{threshold}_plus"] = p_short * poisson.sf(
            threshold - 1, short_rate
        ) + p_long * poisson.sf(threshold - 1, long_rate)
    max_rate = max(short_rate.max(), long_rate.max())
    limit = max(SAVE_THRESHOLDS[-1], int(poisson.ppf(1 - 1e-12, max_rate)) + 3)
    thresholds = np.arange(3, limit + 1, 3)
    result["expected_save_points"] = p_short * poisson.sf(
        thresholds - 1, short_rate[:, None]
    ).sum(axis=1) + p_long * poisson.sf(thresholds - 1, long_rate[:, None]).sum(axis=1)
    return result


def predict_event(rows, event, state, booster=None):
    """Combine appearance scenarios exactly once and return match-level outputs."""
    selected = rows.loc[event_scope(rows, event)]
    p_short = (selected["p_play"] - selected["p_60"]).to_numpy()
    p_long = selected["p_60"].to_numpy()
    if event in COUNTS:
        result = pd.DataFrame(
            0.0,
            index=rows.index,
            columns=[COUNT_OUTPUTS[event], *(SAVE_OUTPUTS if event == "saves" else [])],
        )
        if not selected.empty:
            rate = _conditional_prediction(selected, event, state, booster, long=False)
            short = rate * selected["minutes_if_short"].to_numpy() / 90
            long = rate * selected["minutes_if_long"].to_numpy() / 90
            result.loc[selected.index, COUNT_OUTPUTS[event]] = (
                p_short * short + p_long * long
            )
            if event == "saves":
                for column, prediction in _save_probabilities(
                    short, long, p_short, p_long
                ).items():
                    result.loc[selected.index, column] = prediction
        return result

    if event == "is_defcon":
        result = pd.DataFrame({"p_defcon": 0.0}, index=rows.index)
    else:
        result = pd.DataFrame(
            0.0, index=rows.index, columns=[*BONUS_OUTPUTS, "expected_bonus"]
        )
        result["p_bonus_0"] = 1.0
    if selected.empty:
        return result
    short = _conditional_prediction(selected, event, state, booster, long=False)
    long = _conditional_prediction(selected, event, state, booster, long=True)
    if event == "is_defcon":
        result.loc[selected.index, "p_defcon"] = p_short * short + p_long * long
    else:
        probabilities = p_short[:, None] * short + p_long[:, None] * long
        probabilities[:, 0] += 1 - selected["p_play"].to_numpy()
        result.loc[selected.index, BONUS_OUTPUTS] = probabilities
        result.loc[selected.index, "expected_bonus"] = probabilities @ np.arange(4)
    return result


class PlayerEventModel:
    def __init__(self, artifact):
        if artifact["schema"] != MODEL_SCHEMA:
            raise ValueError("Unsupported player-event model schema")
        self.artifact = artifact
        self.boosters = {
            name: lgb.Booster(model_str=state["booster"])
            for name, state in artifact["events"].items()
            if state["method"] == "lightgbm"
        }

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def predict(self, rows):
        if rows.duplicated(MATCH_KEY).any() or not rows.index.is_unique:
            raise ValueError("Expected one uniquely indexed row per player fixture")
        p_play, p_60 = rows["p_play"], rows["p_60"]
        if not (p_play.between(0, 1) & p_60.between(0, p_play)).all():
            raise ValueError(
                "Expected finite minutes probabilities with 0 <= p_60 <= p_play <= 1"
            )
        return pd.concat(
            [
                rows[[*MATCH_KEY, "gw", "p_play", "p_60"]],
                *(
                    predict_event(
                        rows,
                        event,
                        self.artifact["events"][event],
                        self.boosters.get(event),
                    )
                    for event in EVENTS
                ),
            ],
            axis=1,
        )
