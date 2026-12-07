"""Labels and pre-deadline baseline for player-fixture appearance probabilities."""

import pandas as pd

from app.ml_data.schema import MATCH_KEY

LABEL_COLUMNS = ["played", "played_60"]
PROBABILITY_COLUMNS = ["p_play", "p_60"]
PRIOR_MATCHES = 3


def minute_labels(rows):
    """Keep observed zeros and exclude missing or invalid minutes from both labels."""
    if rows.duplicated(MATCH_KEY).any():
        raise ValueError("Expected one row per season, element and fixture")
    minutes = pd.to_numeric(rows["minutes"], errors="coerce")
    valid = minutes.between(0, 90) & minutes.mod(1).eq(0)
    minutes = minutes.loc[valid]
    return pd.DataFrame({"played": minutes.gt(0), "played_60": minutes.ge(60)})


def position_priors(train, labels):
    """Estimate unconditional appearance rates by position from labelled training rows."""
    priors = labels.groupby(train["position"], observed=True).mean()
    priors.loc["overall"] = labels.mean()
    return priors


def rolling_baseline(rows, priors):
    """Shrink the last six fixture rates by three observations from the position prior."""
    prior = (
        priors.reindex(rows["position"])
        .set_axis(rows.index)
        .fillna(priors.loc["overall"])
    )
    count = rows["prior_matches_6"]
    history = rows[["played_6", "played_60_6"]].set_axis(LABEL_COLUMNS, axis=1)
    # Both rates count appearances over the same fixtures and share the same prior weight.
    return (
        history.mul(count, axis=0)
        .fillna(0)
        .add(prior * PRIOR_MATCHES)
        .div(count + PRIOR_MATCHES, axis=0)
        .set_axis(PROBABILITY_COLUMNS, axis=1)
    )


def compose_probabilities(p_play, p_60_given_play):
    """Convert conditional duration to an unconditional probability on the same rows."""
    if not p_play.index.equals(p_60_given_play.index):
        raise ValueError("Minutes predictions must use the same index and order")
    if not (p_play.between(0, 1) & p_60_given_play.between(0, 1)).all():
        raise ValueError("Minutes probabilities must be finite and in [0, 1]")
    return pd.DataFrame({"p_play": p_play, "p_60": p_play * p_60_given_play})
