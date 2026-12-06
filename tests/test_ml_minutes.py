"""Verify the minute labels and the probability contract used by later models."""

from unittest import TestCase

import pandas as pd

from app.ml.minutes import (
    compose_probabilities,
    minute_labels,
    position_priors,
    rolling_baseline,
)


class MinutesTests(TestCase):
    def test_labels_keep_zero_and_drop_missing_or_invalid_minutes(self):
        rows = pd.DataFrame(
            {
                "season": "2024-25",
                "element": 1,
                "fixture": range(8),
                "minutes": [0, 1, 59, 60, 90, None, -1, 59.5],
            }
        )
        labels = minute_labels(rows)
        self.assertEqual(labels["played"].tolist(), [False, True, True, True, True])
        self.assertEqual(
            labels["played_60"].tolist(), [False, False, False, True, True]
        )
        with self.assertRaisesRegex(ValueError, "one row per season"):
            minute_labels(pd.concat([rows, rows.iloc[:1]]))

    def test_baseline_uses_train_priors_and_shared_denominator(self):
        train = pd.DataFrame({"position": ["DEF", "DEF", "MID", "MID"]})
        labels = pd.DataFrame(
            {
                "played": [False, True, True, False],
                "played_60": [False, True, False, False],
            }
        )
        priors = position_priors(train, labels)
        rows = pd.DataFrame(
            {
                "position": ["DEF", "MID", "DEF", "DEF"],
                "fixture": [40, 40, 41, 42],
                "gw": [1, 1, 2, 2],
                "prior_matches_6": [0, 0, 3, 3],
                "played_6": [None, None, 1.0, 1.0],
                "played_60_6": [None, None, 0.0, 0.0],
            },
            index=[2, 4, 6, 8],
        )
        predictions = rolling_baseline(rows, priors)
        self.assertEqual(predictions["p_play"].tolist(), [0.5, 0.5, 0.75, 0.75])
        self.assertEqual(predictions["p_60"].tolist(), [0.5, 0.0, 0.25, 0.25])
        self.assertTrue(predictions.index.equals(rows.index))

    def test_composition_preserves_index_and_probability_bounds(self):
        play = pd.Series([0, 0.9, 1], index=[4, 5, 6])
        duration = pd.Series([1, 0.8, 1], index=play.index)
        result = compose_probabilities(play, duration)
        self.assertAlmostEqual(result.at[5, "p_60"], 0.72)
        self.assertTrue(result["p_60"].between(0, result["p_play"]).all())
        with self.assertRaisesRegex(ValueError, "same index"):
            compose_probabilities(play, duration[::-1])
        with self.assertRaisesRegex(ValueError, "finite"):
            compose_probabilities(play, duration.where(duration < 1))
