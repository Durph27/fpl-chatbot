"""Predict team goals and clean-sheet probabilities from a saved model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.features import WINDOWS
from app.ml.team_baselines import baseline_goals, form_strengths
from app.ml.team_data import FIXTURE_KEY

MODEL_SCHEMA = 1
DEFAULT_MODEL_PATH = Path("data/ml-models/team-goals.json")
BASELINES = ("venue_average", "recent_form")


def poisson_inputs(rows, rates, clubs, *, recent_form, newly_promoted=False):
    """Encode venue, attack/defense club effects, and optional recent strength."""
    features = {"was_home": rows["was_home"].astype(float)}
    for club in clubs:
        features[f"attack_{club}"] = rows["team_name"].eq(club).astype(float)
        features[f"defense_{club}"] = rows["opponent_name"].eq(club).astype(float)
    if newly_promoted:
        features["attack_newly_promoted"] = (
            rows["team_newly_promoted"].astype(float)
            if "team_newly_promoted" in rows.columns
            else 0.0
        )
        features["defense_newly_promoted"] = (
            rows["opponent_newly_promoted"].astype(float)
            if "opponent_newly_promoted" in rows.columns
            else 0.0
        )
    if recent_form:
        for window in WINDOWS:
            attack, defense = form_strengths(rows, rates, window)
            features[f"attack_form_{window}"] = np.log(attack)
            features[f"defense_form_{window}"] = np.log(defense)
    return pd.DataFrame(features, index=rows.index)


def fixture_predictions(rows, goals):
    """Convert two team scoring means into one forecast per fixture."""
    keys = [*FIXTURE_KEY, "gw"]
    teams = rows.loc[:, [*keys, "was_home"]].assign(expected_goals=np.asarray(goals))
    expected = teams["expected_goals"]
    if (
        teams.duplicated([*FIXTURE_KEY, "was_home"]).any()
        or not (np.isfinite(expected) & expected.gt(0)).all()
    ):
        raise ValueError(
            "Expected two unique fixture sides with finite positive scoring rates"
        )
    home = teams.loc[teams["was_home"], [*keys, "expected_goals"]].rename(
        columns={"expected_goals": "lambda_home"}
    )
    away = teams.loc[~teams["was_home"], [*keys, "expected_goals"]].rename(
        columns={"expected_goals": "lambda_away"}
    )
    result = home.merge(away, on=keys, validate="one_to_one")
    if 2 * len(result) != len(teams):
        raise ValueError("Each predicted fixture needs both a home and away team")
    return result.assign(
        p_cs_home=np.exp(-result["lambda_away"]),
        p_cs_away=np.exp(-result["lambda_home"]),
    )


class TeamGoalsModel:
    def __init__(self, artifact):
        if artifact["schema"] != MODEL_SCHEMA:
            raise ValueError("Unsupported team goals model schema")
        self.artifact = artifact

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def expected_goals(self, rows):
        method = self.artifact["selected"]
        rates = self.artifact["league_rates"]
        if method["method"] in BASELINES:
            return baseline_goals(rows, rates, method["method"])
        coefficients = pd.Series(method["coefficients"], dtype=float)
        features = poisson_inputs(
            rows,
            rates,
            self.artifact["clubs"],
            recent_form=method["recent_form"],
            newly_promoted=bool(method.get("newly_promoted", False)),
        )
        return np.exp(method["intercept"] + features.dot(coefficients)).to_numpy()

    def predict(self, rows):
        """Return scoring means and clean-sheet probabilities on the fixture key."""
        return fixture_predictions(rows, self.expected_goals(rows))
