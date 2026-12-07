"""Verify zero-leakage feature enrichments, team flags, and ensemble contracts."""

from unittest import TestCase

import numpy as np
import pandas as pd

from app.ml.features import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    PRIOR_SEASON_COLUMNS,
    build_features,
)
from app.ml.optimize_xpts import (
    add_hurdle_features,
    blend_predictions,
    enforce_haul_hierarchy,
    enforce_return_hierarchy,
    hurdle_expected_points,
    simplex_grid,
)
from app.ml.team_data import build_team_features


def _multi_season_matches():
    rows = []
    # 2023-24: player 1 plays 180 mins (2 matches), player 2 plays 45 mins (< 90 min threshold)
    for fix, gw, dt, pts1, g1, xg1, pts2, min2 in (
        (1, 1, "2023-08-12", 7, 1, 0.6, 1, 45),
        (2, 2, "2023-08-19", 5, 0, 0.4, 0, 0),
    ):
        rows.extend(
            [
                {
                    "season": "2023-24",
                    "element": 1,
                    "player_key": "code:101",
                    "fixture": fix,
                    "gw": gw,
                    "kickoff_time": pd.Timestamp(dt),
                    "team_name": "A",
                    "opponent_name": "B",
                    "position": "MID",
                    "is_manager": False,
                    "was_home": True,
                    "team_h_score": 2,
                    "team_a_score": 1,
                    "total_points": pts1,
                    "minutes": 90,
                    "starts": 1,
                    "goals_scored": g1,
                    "assists": 1 if gw == 2 else 0,
                    "clean_sheets": 0,
                    "saves": 0,
                    "defensive_contribution": 0,
                    "expected_goals": xg1,
                    "expected_assists": 0.25,
                    "expected_goals_conceded": 1.1,
                    "ict_index": 5.0,
                    "threat": 20.0,
                    "creativity": 15.0,
                    "bps": 24,
                    "value": 80,
                    "selected": 1000 * gw,
                    "transfers_balance": 100 * gw,
                },
                {
                    "season": "2023-24",
                    "element": 2,
                    "player_key": "code:102",
                    "fixture": fix,
                    "gw": gw,
                    "kickoff_time": pd.Timestamp(dt),
                    "team_name": "B",
                    "opponent_name": "A",
                    "position": "MID",
                    "is_manager": False,
                    "was_home": False,
                    "team_h_score": 2,
                    "team_a_score": 1,
                    "total_points": pts2,
                    "minutes": min2,
                    "starts": 0,
                    "goals_scored": 0,
                    "assists": 0,
                    "clean_sheets": 0,
                    "saves": 0,
                    "defensive_contribution": 0,
                    "expected_goals": 0.1,
                    "expected_assists": 0.05,
                    "expected_goals_conceded": 1.8,
                    "ict_index": 1.0,
                    "threat": 2.0,
                    "creativity": 1.0,
                    "bps": 5,
                    "value": 50,
                    "selected": 200,
                    "transfers_balance": -10,
                },
            ]
        )
    # 2024-25: 2 GWs for players 1 & 2, plus GW3
    for fix, gw, dt, sel1, tb1 in (
        (10, 1, "2024-08-17", 5000, 300),
        (11, 2, "2024-08-24", 7500, 1200),
        (12, 3, "2024-08-31", 999999, 999999),
    ):
        rows.extend(
            [
                {
                    "season": "2024-25",
                    "element": 1,
                    "player_key": "code:101",
                    "fixture": fix,
                    "gw": gw,
                    "kickoff_time": pd.Timestamp(dt),
                    "team_name": "A",
                    "opponent_name": "B",
                    "position": "MID",
                    "is_manager": False,
                    "was_home": True,
                    "team_h_score": 1,
                    "team_a_score": 0,
                    "total_points": 6,
                    "minutes": 90,
                    "starts": 1,
                    "goals_scored": 0,
                    "assists": 1,
                    "clean_sheets": 1,
                    "saves": 0,
                    "defensive_contribution": 0,
                    "expected_goals": 0.3,
                    "expected_assists": 0.4,
                    "expected_goals_conceded": 0.4,
                    "ict_index": 4.0,
                    "threat": 10.0,
                    "creativity": 20.0,
                    "bps": 22,
                    "value": 90,
                    "selected": sel1,
                    "transfers_balance": tb1,
                },
                {
                    "season": "2024-25",
                    "element": 2,
                    "player_key": "code:102",
                    "fixture": fix,
                    "gw": gw,
                    "kickoff_time": pd.Timestamp(dt),
                    "team_name": "B",
                    "opponent_name": "A",
                    "position": "MID",
                    "is_manager": False,
                    "was_home": False,
                    "team_h_score": 1,
                    "team_a_score": 0,
                    "total_points": 2,
                    "minutes": 90,
                    "starts": 1,
                    "goals_scored": 0,
                    "assists": 0,
                    "clean_sheets": 0,
                    "saves": 0,
                    "defensive_contribution": 0,
                    "expected_goals": 0.05,
                    "expected_assists": 0.05,
                    "expected_goals_conceded": 1.4,
                    "ict_index": 1.2,
                    "threat": 2.0,
                    "creativity": 3.0,
                    "bps": 10,
                    "value": 50,
                    "selected": 300,
                    "transfers_balance": 5,
                },
            ]
        )
    return pd.DataFrame(rows)


class OptimizationTests(TestCase):
    def test_value_and_cross_season_priors_have_zero_leakage(self):
        matches = _multi_season_matches()
        features = build_features(matches)
        for col in ("player_value", "value_vs_position", *PRIOR_SEASON_COLUMNS):
            self.assertIn(col, BASE_FEATURE_COLUMNS)
            self.assertIn(col, FEATURE_COLUMNS)

        p1_23 = features[features["season"].eq("2023-24") & features["element"].eq(1)]
        self.assertTrue(p1_23[list(PRIOR_SEASON_COLUMNS)].isna().all().all())

        p1_24 = features[
            features["season"].eq("2024-25") & features["element"].eq(1)
        ].sort_values("gw")
        # 2024-25 GW1/2/3 prices: player 1 = 9.0, player 2 = 5.0 -> median = 7.0 -> +2.0
        self.assertEqual(p1_24["player_value"].tolist(), [9.0, 9.0, 9.0])
        self.assertEqual(p1_24["value_vs_position"].tolist(), [2.0, 2.0, 2.0])
        # Prior from 2023-24: 180 mins, 12 base_points (6.0/90), 1.0 xG (0.5/90), 0.5 xA (0.25/90)
        self.assertEqual(p1_24["prev_season_minutes"].tolist(), [180.0, 180.0, 180.0])
        np.testing.assert_allclose(p1_24["prev_season_base_points_per90"], 6.0)
        np.testing.assert_allclose(p1_24["prev_season_xg_per90"], 0.5)
        np.testing.assert_allclose(p1_24["prev_season_xa_per90"], 0.25)
        np.testing.assert_allclose(p1_24["prev_season_goals_per90"], 0.5)
        np.testing.assert_allclose(p1_24["prev_season_assists_per90"], 0.5)

        # Player 2 had 45 mins (< 90) in 2023-24 -> minutes kept, per90s masked to NaN
        p2_24 = features[features["season"].eq("2024-25") & features["element"].eq(2)]
        self.assertTrue(p2_24["prev_season_minutes"].eq(45.0).all())
        self.assertTrue(p2_24["prev_season_base_points_per90"].isna().all())

        # Lag-1 market features and team xGC strictly use prior eligible fixtures
        gw3 = p1_24[p1_24["gw"].eq(3)].iloc[0]
        self.assertEqual(gw3["selected_lag1"], 7500.0)
        self.assertEqual(gw3["transfers_balance_lag1"], 1200.0)
        self.assertAlmostEqual(gw3["team_xgc_6"], 0.4)
        self.assertAlmostEqual(gw3["opponent_xgc_6"], 1.4)

        # Mutate 2024-25 future outcomes and add a future 2025-26 season -> 2024-25 features unchanged
        mutated = matches.copy()
        mutated.loc[mutated["season"].eq("2024-25") & mutated["gw"].ge(3), ["total_points", "minutes", "selected", "transfers_balance", "expected_goals_conceded"]] = 999
        future_row = mutated.iloc[-2:].copy()
        future_row["season"] = "2025-26"
        future_row["kickoff_time"] = pd.Timestamp("2025-08-16")
        future_row["total_points"] = 50
        mutated = pd.concat([mutated, future_row], ignore_index=True)
        changed = build_features(mutated)
        left = features[features["season"].eq("2024-25") & features["gw"].eq(3)].set_index(["season", "element", "fixture"]).sort_index()
        right = changed[changed["season"].eq("2024-25") & changed["gw"].eq(3)].set_index(["season", "element", "fixture"]).sort_index()
        pd.testing.assert_frame_equal(left[list(FEATURE_COLUMNS)], right[list(FEATURE_COLUMNS)])

    def test_team_newly_promoted_flags(self):
        fixtures = pd.DataFrame(
            [
                ("2023-24", 1, 1, "2023-08-12", "A", "B", 1, 0),
                ("2024-25", 2, 1, "2024-08-17", "A", "C", 2, 0),
            ],
            columns=[
                "season",
                "fixture",
                "gw",
                "kickoff_time",
                "home_team",
                "away_team",
                "team_h_score",
                "team_a_score",
            ],
        )
        teams = build_team_features(fixtures).set_index(["season", "team_name"])
        self.assertEqual(teams.at[("2023-24", "A"), "team_newly_promoted"], 0.0)
        self.assertEqual(teams.at[("2024-25", "A"), "team_newly_promoted"], 0.0)
        self.assertEqual(teams.at[("2024-25", "A"), "opponent_newly_promoted"], 1.0)
        self.assertEqual(teams.at[("2024-25", "C"), "team_newly_promoted"], 1.0)
        self.assertEqual(teams.at[("2024-25", "C"), "opponent_newly_promoted"], 0.0)

        single = build_team_features(fixtures[fixtures["season"].eq("2024-25")], previous_clubs={"A", "B"}).set_index("team_name")
        self.assertEqual(single.at["A", "team_newly_promoted"], 0.0)
        self.assertEqual(single.at["C", "team_newly_promoted"], 1.0)

    def test_ensemble_blending_hurdle_and_bounds(self):
        grid = simplex_grid(0.05)
        self.assertEqual(len(grid), 231)
        for triple in grid:
            self.assertTrue(all(w >= 0.0 for w in triple))
            self.assertAlmostEqual(sum(triple), 1.0)

        blended = blend_predictions([2.0, 4.0], [3.0, 6.0], [5.0, 8.0], [0.5, 0.3, 0.2])
        np.testing.assert_allclose(blended, [2.9, 5.4])
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            blend_predictions([1.0], [1.0], [1.0], [0.5, 0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            blend_predictions([1.0], [1.0], [1.0], [-0.1, 0.6, 0.5])

        hurdle_df = add_hurdle_features(
            pd.DataFrame({"p_play": [0.0, 0.8, 0.5], "p_60": [0.0, 0.6, 0.6]})
        )
        np.testing.assert_allclose(hurdle_df["p_60_given_play"], [0.0, 0.75, 1.0])
        pts = hurdle_expected_points([0.0, 0.8], [4.0, 5.0], [0.0, 0.2])
        np.testing.assert_allclose(pts, [0.0, 4.2])
        with self.assertRaisesRegex(ValueError, "Invalid hurdle"):
            hurdle_expected_points([1.2], [3.0], [0.0])

        p8, p10 = enforce_haul_hierarchy([-0.1, 0.15, 0.30, 1.2], [0.05, 0.25, 0.12, 0.8])
        np.testing.assert_allclose(p8, [0.0, 0.15, 0.30, 1.0])
        np.testing.assert_allclose(p10, [0.0, 0.15, 0.12, 0.8])
        self.assertTrue(np.all((p10 >= 0.0) & (p10 <= p8) & (p8 <= 1.0)))
        with self.assertRaisesRegex(ValueError, "finite"):
            enforce_haul_hierarchy([0.2], [np.nan])

        r5, r8, r10 = enforce_return_hierarchy(
            [-0.2, 0.25, 0.40, 1.3], [0.10, 0.30, 0.18, 0.50], [0.05, 0.35, 0.20, 0.60]
        )
        np.testing.assert_allclose(r5, [0.0, 0.25, 0.40, 1.0])
        np.testing.assert_allclose(r8, [0.0, 0.25, 0.18, 0.50])
        np.testing.assert_allclose(r10, [0.0, 0.25, 0.18, 0.50])
        self.assertTrue(np.all((r10 >= 0.0) & (r10 <= r8) & (r8 <= r5) & (r5 <= 1.0)))
        with self.assertRaisesRegex(ValueError, "finite"):
            enforce_return_hierarchy([np.nan], [0.2], [0.1])
