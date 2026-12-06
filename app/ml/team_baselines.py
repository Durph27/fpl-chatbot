"""Venue-average and recent-form baselines for team goals."""

import numpy as np

PRIOR_FIXTURES = 4


def league_rates(train):
    """Use only training goals to estimate scoring rates for each venue."""
    return {
        "overall": float(train["goals_for"].mean()),
        "home": float(train.loc[train["was_home"], "goals_for"].mean()),
        "away": float(train.loc[~train["was_home"], "goals_for"].mean()),
    }


def form_strengths(rows, rates, window):
    """Shrink recent goals scored and conceded toward the league mean."""
    attack_count = rows[f"prior_matches_{window}"]
    defense_count = rows[f"opponent_prior_matches_{window}"]
    attack = rows[f"goals_for_{window}"].fillna(0) * attack_count
    defense = rows[f"opponent_goals_against_{window}"].fillna(0) * defense_count
    prior = PRIOR_FIXTURES * rates["overall"]
    return (
        (attack + prior) / (attack_count + PRIOR_FIXTURES) / rates["overall"],
        (defense + prior) / (defense_count + PRIOR_FIXTURES) / rates["overall"],
    )


def baseline_goals(rows, rates, method):
    venue = np.where(rows["was_home"], rates["home"], rates["away"])
    if method == "venue_average":
        return venue
    if method == "recent_form":
        attack, defense = form_strengths(rows, rates, window=6)
        return venue * attack.to_numpy() * defense.to_numpy()
    raise ValueError(f"Unknown goals baseline: {method}")
