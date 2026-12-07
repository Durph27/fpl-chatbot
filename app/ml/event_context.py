"""Replay pre-deadline minutes and team forecasts for player event models."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from app.ml.features import PLAYER_POSITIONS, RESULT_DELAY
from app.ml.minutes import minute_labels, position_priors, rolling_baseline
from app.ml.minutes_model import model_inputs
from app.ml.team_baselines import league_rates
from app.ml.team_data import FIXTURE_KEY
from app.ml.team_model import MODEL_SCHEMA, TeamGoalsModel
from app.ml.train_team_goals import fit_poisson

MINUTE_FEATURES = [
    "position",
    "was_home",
    "player_value",
    "value_vs_position",
    "prev_season_minutes",
    "minutes_ewma",
    "player_rest_days",
    "team_rest_days",
    *(
        f"{field}_{window}"
        for window in (3, 6, 10)
        for field in ("minutes", "starts", "played", "played_60", "prior_matches")
    ),
]
MINUTES_ROUNDS = 85
BLOCK_GAMEWEEKS = 10


def before_cutoff(rows, cutoff):
    return rows.loc[
        rows["feature_cutoff"].lt(cutoff)
        & (rows["kickoff_time"] + RESULT_DELAY < cutoff)
    ]


def _minutes_forecast(train, targets):
    labels = minute_labels(train)
    if labels.empty:
        priors = pd.DataFrame(
            {"played": 0.50, "played_60": 0.35},
            index=[*PLAYER_POSITIONS, "overall"],
        )
    else:
        priors = position_priors(train, labels)
    probabilities = rolling_baseline(targets, priors)
    played = labels.index[labels["played"]]
    if len(labels) >= 3000:
        params = {
            "objective": "binary",
            "learning_rate": 0.06,
            "num_leaves": 15,
            "min_data_in_leaf": 120,
            "lambda_l2": 2.0,
            "num_threads": 4,
            "force_col_wise": True,
            "deterministic": True,
            "seed": 42,
            "verbosity": -1,
        }
        inputs = model_inputs(targets, MINUTE_FEATURES)
        guesses = []
        for name, index in (("played", labels.index), ("played_60", played)):
            training = lgb.Dataset(
                model_inputs(train.loc[index], MINUTE_FEATURES),
                label=labels.loc[index, name],
            )
            booster = lgb.train(params, training, num_boost_round=MINUTES_ROUNDS)
            guesses.append(booster.predict(inputs, num_threads=4))
        probabilities["p_play"] = guesses[0]
        probabilities["p_60"] = guesses[0] * guesses[1]
    for name, eligible, default in (
        ("minutes_if_short", train["minutes"].between(1, 59), 25.0),
        ("minutes_if_long", train["minutes"].between(60, 90), 82.0),
    ):
        played_rows = train.loc[eligible & train.index.isin(played)]
        by_position = played_rows.groupby("position")["minutes"].mean()
        fallback = played_rows["minutes"].mean() if len(played_rows) else default
        probabilities[name] = targets["position"].map(by_position).fillna(fallback)
    return probabilities


def upstream_context(history, team_history, targets, target_teams):
    cutoff = targets["feature_cutoff"].min()
    minutes = _minutes_forecast(before_cutoff(history, cutoff), targets)
    completed_teams = before_cutoff(team_history, cutoff)
    if len(completed_teams) >= 200:
        rates = league_rates(completed_teams)
        clubs = sorted(completed_teams["team_name"].unique().tolist())
        selected = fit_poisson(
            completed_teams,
            rates,
            clubs,
            recent_form=True,
            alpha=0.08,
            newly_promoted=completed_teams["season"].nunique() >= 2,
            recency_decay=0.75,
        )
    else:
        rates = {"overall": 1.35, "home": 1.50, "away": 1.20}
        selected, clubs = {"method": "recent_form"}, []
    model = TeamGoalsModel(
        {
            "schema": MODEL_SCHEMA,
            "selected": selected,
            "league_rates": rates,
            "clubs": clubs,
        }
    )
    forecasts = model.predict(target_teams)
    aligned = targets[[*FIXTURE_KEY, "was_home"]].merge(
        forecasts, on=FIXTURE_KEY, how="left", validate="many_to_one"
    )
    if aligned["lambda_home"].isna().any():
        raise ValueError("Missing a team forecast for a player fixture")
    home = aligned["was_home"]
    minutes["team_expected_goals"] = np.where(
        home, aligned["lambda_home"], aligned["lambda_away"]
    )
    minutes["opponent_expected_goals"] = np.where(
        home, aligned["lambda_away"], aligned["lambda_home"]
    )
    return targets.join(minutes)


def replay_context(rows, team_rows):
    """Use fixed upstream settings and expanding samples before each block."""
    predictions = []
    gameweek_block = (rows["gw"] - 1) // BLOCK_GAMEWEEKS
    for (season, block), targets in rows.groupby(["season", gameweek_block], sort=True):
        target_teams = team_rows.loc[
            team_rows["season"].eq(season)
            & ((team_rows["gw"] - 1) // BLOCK_GAMEWEEKS).eq(block)
        ]
        predictions.append(upstream_context(rows, team_rows, targets, target_teams))
    return pd.concat(predictions).sort_index()
