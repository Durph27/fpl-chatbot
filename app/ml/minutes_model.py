"""Load a trained minutes model and score pre-deadline player-fixture features."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from app.ml.features import PLAYER_POSITIONS
from app.ml.minutes import LABEL_COLUMNS, compose_probabilities, rolling_baseline
from app.ml_data.schema import MATCH_KEY

MODEL_SCHEMA = 1
DEFAULT_MODEL_PATH = Path("data/ml-models/minutes.json")


def model_inputs(rows, columns):
    inputs = rows.loc[:, columns].copy()
    inputs["position"] = pd.Categorical(inputs["position"], categories=PLAYER_POSITIONS)
    return inputs


def apply_calibration(probabilities, calibration):
    if calibration is None:
        return probabilities
    return np.interp(probabilities, calibration["input"], calibration["output"])


class MinutesModel:
    """Predict P(play) and P(60+ minutes) before applying availability rules."""

    def __init__(self, artifact):
        if artifact["schema"] != MODEL_SCHEMA:
            raise ValueError("Unsupported minutes model schema")
        self.artifact = artifact
        self.priors = pd.DataFrame.from_dict(
            artifact["priors"], orient="index", columns=LABEL_COLUMNS
        )
        self.boosters = {
            name: lgb.Booster(model_str=head["booster"])
            for name, head in artifact["heads"].items()
            if head["method"] != "baseline"
        }

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def predict(self, rows):
        """Return keys and two coherent probabilities in input row order."""
        keys = rows[MATCH_KEY]
        if keys.duplicated().any():
            raise ValueError("Expected one row per season, element and fixture")
        if rows.empty:
            return keys.assign(
                p_play=pd.Series(dtype=float), p_60=pd.Series(dtype=float)
            )
        baseline = rolling_baseline(rows, self.priors)
        heads = {
            "played": baseline["p_play"],
            "played_60": baseline["p_60"].div(baseline["p_play"]).fillna(0),
        }
        if self.boosters:
            inputs = model_inputs(rows, self.artifact["features"])
            for name, booster in self.boosters.items():
                raw = booster.predict(inputs, validate_features=True, num_threads=1)
                calibration = self.artifact["heads"][name]["calibration"]
                heads[name] = pd.Series(
                    apply_calibration(raw, calibration), index=rows.index
                )
        probabilities = compose_probabilities(heads["played"], heads["played_60"])
        return pd.concat([keys, probabilities], axis=1)
