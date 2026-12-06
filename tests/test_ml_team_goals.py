"""Protect fixture aggregation and the team model's pre-deadline contract."""

from unittest import TestCase

import numpy as np
import pandas as pd

from app.ml.team_baselines import baseline_goals
from app.ml.team_data import build_team_features, collapse_fixture_scores
from app.ml.team_model import fixture_predictions


class TeamGoalsTests(TestCase):
    def test_collapse_keeps_a_goalless_draw_and_rejects_conflicts(self):
        home = {
            "season": "2024-25",
            "fixture": 7,
            "gw": 1,
            "kickoff_time": "2024-08-17T15:00:00Z",
            "team_h_score": 0,
            "team_a_score": 0,
            "was_home": True,
            "team_name": "A",
            "opponent_name": "B",
        }
        away = {**home, "was_home": False, "team_name": "B", "opponent_name": "A"}
        fixtures = collapse_fixture_scores(pd.DataFrame([home, home, home, away]))
        self.assertEqual(
            fixtures[["team_h_score", "team_a_score"]].values.tolist(), [[0, 0]]
        )
        with self.assertRaisesRegex(ValueError, "sides disagree"):
            collapse_fixture_scores(pd.DataFrame([home, {**away, "team_a_score": 1}]))
        with self.assertRaisesRegex(ValueError, "Conflicting data"):
            collapse_fixture_scores(
                pd.DataFrame([home, away, {**home, "team_h_score": 1}])
            )

    def test_double_gameweek_and_unfinished_fixtures_cannot_change_form(self):
        fixtures = pd.DataFrame(
            [
                (1, 1, "2024-08-17T14:00:00Z", "A", "B", 2, 1),
                (2, 2, "2024-08-24T14:00:00Z", "A", "C", np.nan, np.nan),
                (3, 3, "2024-09-01T14:00:00Z", "A", "B", 0, 3),
                (4, 3, "2024-09-05T14:00:00Z", "C", "A", 1, 4),
            ],
            columns=[
                "fixture",
                "gw",
                "kickoff_time",
                "home_team",
                "away_team",
                "team_h_score",
                "team_a_score",
            ],
        ).assign(season="2024-25")
        features = build_team_features(fixtures)
        targets = features.loc[features["gw"].eq(3) & features["team_name"].eq("A")]
        self.assertEqual(targets["prior_matches_6"].tolist(), [1, 1])
        self.assertEqual(targets["goals_for_6"].tolist(), [2, 2])
        self.assertEqual(targets["feature_cutoff"].nunique(), 1)
        self.assertEqual(targets["opponent_prior_matches_6"].tolist(), [1, 0])

        fixtures.loc[fixtures["gw"].eq(3), "team_h_score"] = 9
        changed = build_team_features(fixtures)
        form_columns = [
            "feature_cutoff",
            "prior_matches_6",
            "goals_for_6",
            "opponent_goals_against_6",
        ]
        pd.testing.assert_frame_equal(
            targets[form_columns], changed.loc[targets.index, form_columns]
        )

        early = build_team_features(fixtures, as_of=pd.Timestamp("2024-08-17T16:00:00"))
        self.assertEqual(early.loc[targets.index, "prior_matches_6"].tolist(), [0, 0])
        baseline = baseline_goals(
            early.loc[targets.index],
            {"home": 1.6, "away": 1.2, "overall": 1.4},
            "recent_form",
        )
        np.testing.assert_allclose(baseline, [1.6, 1.2])

    def test_clean_sheets_use_the_other_teams_scoring_rate(self):
        rows = pd.DataFrame(
            {
                "season": ["2024-25", "2024-25"],
                "fixture": [7, 7],
                "gw": [1, 1],
                "was_home": [False, True],
            }
        )
        prediction = fixture_predictions(rows, [0.9, 1.6]).iloc[0]
        self.assertAlmostEqual(prediction["p_cs_home"], np.exp(-0.9))
        self.assertAlmostEqual(prediction["p_cs_away"], np.exp(-1.6))
        with self.assertRaisesRegex(ValueError, "both a home and away team"):
            fixture_predictions(rows.iloc[:1], [1.2])
