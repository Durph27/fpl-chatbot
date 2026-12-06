"""Guard event timing, availability mixtures, and FPL event scoring inputs."""

from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.stats import poisson

from app.ml.event_context import before_cutoff
from app.ml.event_data import _event_history
from app.ml.player_events import BONUS_OUTPUTS, event_labels, predict_event


class PlayerEventTests(TestCase):
    def test_event_history_cannot_see_targets_or_results_after_cutoff(self):
        rows = pd.DataFrame(
            {
                "gw": [1, 2, 3, 3],
                "kickoff_time": pd.to_datetime(
                    ["2025-08-16", "2025-08-31", "2025-08-30", "2025-09-03"]
                ),
                "feature_cutoff": pd.to_datetime(
                    ["2025-08-15", "2025-08-22", "2025-08-29", "2025-08-29"]
                ),
                "minutes": [90, 90, 90, 90],
                "goals_scored": [1, 3, 4, 5],
                "assists": [0, 2, 3, 4],
                "saves": [3, 4, 5, 6],
                "bonus": [2, 3, 1, 2],
                "is_defcon": [1, 0, 1, 0],
            }
        ).sort_values("kickoff_time")
        original = _event_history(rows).loc[[2, 3]]
        self.assertEqual(original["goals_scored_sum"].tolist(), [1, 1])
        self.assertEqual(original["goals_scored_exposure"].tolist(), [1, 1])
        self.assertEqual(original["is_defcon_1_count"].tolist(), [1, 1])
        rows.loc[
            [1, 2, 3],
            ["goals_scored", "assists", "saves", "bonus", "is_defcon", "minutes"],
        ] = 0
        pd.testing.assert_frame_equal(original, _event_history(rows).loc[[2, 3]])
        self.assertEqual(
            before_cutoff(rows, pd.Timestamp("2025-08-29")).index.tolist(), [0]
        )

    def test_saves_convert_each_minutes_scenario_before_counting_points(self):
        rows = pd.DataFrame(
            {
                "season": ["2025-26", "2025-26", "2025-26"],
                "position": ["GK", "GK", "DEF"],
                "p_play": [0.8, 0, 0.9],
                "p_60": [0.5, 0, 0.8],
                "minutes_if_short": [30, 30, 30],
                "minutes_if_long": [90, 90, 90],
                "saves_sum": [0, 0, 0],
                "saves_exposure": [0, 0, 0],
            }
        )
        state = {"prior": {"overall": 3.0, "positions": {}}}
        scored = predict_event(rows, "saves", state)
        self.assertAlmostEqual(scored.at[0, "expected_saves"], 1.8)
        self.assertAlmostEqual(
            scored.at[0, "p_saves_3_plus"],
            0.3 * poisson.sf(2, 1) + 0.5 * poisson.sf(2, 3),
        )
        self.assertGreater(
            scored.at[0, "expected_save_points"], scored.at[0, "p_saves_3_plus"]
        )
        self.assertTrue(scored.loc[[1, 2]].eq(0).all().all())

    def test_bonus_and_defcon_mix_nonappearance_once(self):
        rows = pd.DataFrame(
            {
                "season": ["2025-26", "2025-26", "2024-25"],
                "position": ["DEF", "GK", "DEF"],
                "p_play": [0.8, 0, 0.6],
                "p_60": [0.5, 0, 0.4],
                **{f"bonus_{i}_count": 0 for i in range(4)},
                **{f"is_defcon_{i}_count": 0 for i in range(2)},
            }
        )
        bonus = predict_event(
            rows, "bonus", {"prior": {"overall": [0.4, 0.2, 0.3, 0.1]}}
        )
        np.testing.assert_allclose(bonus[BONUS_OUTPUTS].sum(axis=1), 1)
        self.assertAlmostEqual(bonus.at[0, "p_bonus_0"], 0.52)
        self.assertEqual(bonus.at[1, "p_bonus_0"], 1)
        defcon = predict_event(rows, "is_defcon", {"prior": {"overall": [0.6, 0.4]}})
        np.testing.assert_allclose(defcon["p_defcon"], [0.32, 0, 0])
        labels = rows.assign(minutes=[0, 0, 90], goals_scored=[0, 0, np.nan])
        self.assertEqual(event_labels(labels, "goals_scored").index.tolist(), [0, 1])
        with self.assertRaisesRegex(ValueError, "zero-minute"):
            event_labels(labels.assign(goals_scored=[1, 0, 0]), "goals_scored")
