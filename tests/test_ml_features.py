"""Check temporal feature eligibility and the public model input contract."""

from unittest import TestCase

import pandas as pd

from app.ml.features import FEATURE_COLUMNS, TARGET_COLUMNS, build_features

SEASON = "2025-26"
CUTOFF = pd.Timestamp("2025-09-13T12:00:00")


def _fixture(season, fixture, gw, date, points, minutes, xg, score=(2, 0)):
    return [
        {
            "season": season,
            "element": element,
            "player_key": f"code:{element}",
            "fixture": fixture,
            "gw": gw,
            "kickoff_time": pd.Timestamp(date),
            "team_name": "A" if home else "B",
            "opponent_name": "B" if home else "A",
            "position": "GKP" if element == 2 else "MID",
            "is_manager": False,
            "was_home": home,
            "team_h_score": score[0],
            "team_a_score": score[1],
            "total_points": points,
            "minutes": minutes,
            "expected_goals": xg,
            "expected_assists": xg,
            "saves": 2 if element == 2 else 0,
            "clean_sheets": int(home and score[1] == 0 and minutes >= 60),
        }
        for element, home in ((1, True), (2, False), (3, True))
    ]


def _matches():
    return pd.DataFrame(
        _fixture(SEASON, 1, 1, "2025-09-01", 2, 90, 0.4)
        + _fixture(SEASON, 2, 2, "2025-09-08", 0, 0, 0.0, score=(0, 1))
        + _fixture(SEASON, 3, 1, "2025-09-15", 99, 90, 99.0)
        + _fixture(SEASON, 4, 3, "2025-09-14", 8, 80, 1.1)
        + _fixture(SEASON, 5, 3, "2025-09-18", 6, 60, 0.8)
        + _fixture(SEASON, 6, 4, "2025-09-10", 99, 90, 99.0)
        + _fixture(SEASON, 7, 2, "2025-09-13T11:00:00", 99, 90, 99.0)
    )


def _deadlines():
    return pd.DataFrame(
        [
            {
                "season": SEASON,
                "gw": 3,
                "deadline_time": CUTOFF,
                "deadline_source": "events",
            }
        ]
    )


def _snapshots():
    return pd.DataFrame(
        [
            {
                "season": SEASON,
                "element": 1,
                "fpl_code": code,
                "gw": gw,
                "captured_at": CUTOFF + pd.Timedelta(hours=hours),
                "deadline_time": CUTOFF,
                "status": status,
                "chance_of_playing_next_round": chance,
            }
            for code, gw, hours, status, chance in (
                (1, 3, -5, "d", 50),
                (1, 3, -2, "d", 75),
                (999, 3, -1, "a", 100),
                (1, 3, 0, "a", 100),
                (1, 3, 1, "a", 100),
                (1, 4, -1, "a", 100),
            )
        ]
    )


class FeatureTests(TestCase):
    def test_double_gameweek_shares_predeadline_history(self):
        result = build_features(_matches(), _deadlines())
        target = result[result["gw"].eq(3) & result["element"].eq(1)]
        self.assertEqual(target["fixture"].tolist(), [4, 5])
        self.assertEqual(target["feature_cutoff"].tolist(), [CUTOFF, CUTOFF])
        self.assertEqual(target["points_6"].tolist(), [1.0, 1.0])
        self.assertEqual(target["minutes_6"].tolist(), [45.0, 45.0])
        self.assertEqual(target["prior_matches_6"].tolist(), [2, 2])
        self.assertEqual(target["played_6"].tolist(), [0.5, 0.5])
        self.assertEqual(target["played_60_6"].tolist(), [0.5, 0.5])
        self.assertEqual(target["clean_sheet_given_60_6"].tolist(), [1.0, 1.0])
        self.assertEqual(target["xg_per90_6"].tolist(), [0.4, 0.4])
        self.assertAlmostEqual(target.iloc[0]["points_ewma"], 2 * 0.8 / 1.8)
        self.assertEqual(target["team_goals_for_6"].tolist(), [1.0, 1.0])
        self.assertEqual(target["opponent_goals_for_6"].tolist(), [0.5, 0.5])
        self.assertEqual(target["team_prior_matches_6"].tolist(), [2, 2])

    def test_target_and_ineligible_rows_cannot_change_features(self):
        matches = _matches()
        original = build_features(matches, _deadlines())
        fields = [
            "total_points",
            "minutes",
            "expected_goals",
            "expected_assists",
            "saves",
            "clean_sheets",
            "team_h_score",
            "team_a_score",
        ]
        matches.loc[matches["fixture"].ge(3), fields] = 999
        changed = build_features(matches.sample(frac=1, random_state=2), _deadlines())
        index = ["season", "element", "fixture"]
        left = original[original["gw"].eq(3)].set_index(index).sort_index()
        right = changed[changed["gw"].eq(3)].set_index(index).sort_index()
        pd.testing.assert_frame_equal(
            left[list(FEATURE_COLUMNS)], right[list(FEATURE_COLUMNS)]
        )
        self.assertTrue(set(TARGET_COLUMNS).isdisjoint(FEATURE_COLUMNS))
        self.assertTrue(right["total_points"].eq(999).all())

    def test_snapshot_must_be_before_cutoff_and_match_player_code(self):
        result = build_features(_matches(), _deadlines(), _snapshots())
        target = result[result["gw"].eq(3) & result["element"].eq(1)]
        self.assertEqual(target["status"].tolist(), ["d", "d"])
        self.assertEqual(target["chance_of_playing_next_round"].tolist(), [75, 75])
        self.assertEqual(target["snapshot_age_hours"].tolist(), [2.0, 2.0])
        self.assertTrue(result.loc[result["element"].eq(2), "status"].isna().all())

    def test_snapshot_deadline_fills_gap_and_events_take_priority(self):
        snapshots = _snapshots()
        fallback = build_features(_matches(), snapshots=snapshots)
        target = fallback.loc[fallback["gw"].eq(3)]
        self.assertTrue(target["deadline_source"].eq("snapshot").all())
        self.assertTrue(target["feature_cutoff"].eq(CUTOFF).all())

        earlier = CUTOFF - pd.Timedelta(hours=3)
        result = build_features(
            _matches(), _deadlines().assign(deadline_time=earlier), snapshots
        )
        target = result.loc[result["gw"].eq(3) & result["element"].eq(1)]
        self.assertTrue(target["deadline_source"].eq("events").all())
        self.assertTrue(target["feature_cutoff"].eq(earlier).all())
        self.assertTrue(target["chance_of_playing_next_round"].eq(50).all())

    def test_season_position_and_missing_xg_and_minutes(self):
        matches = pd.DataFrame(
            _fixture("2024-25", 1, 1, "2024-08-01", 2, 90, 0.9)
            + _fixture(SEASON, 1, 1, "2025-08-01", 0, 0, None)
            + _fixture(SEASON, 2, 2, "2025-08-08", 0, 0, 0.0)
            + _fixture(SEASON, 3, 3, "2025-08-15", 4, 75, 0.8)
        )
        matches.loc[
            matches["season"].eq("2024-25") & matches["element"].eq(1), "position"
        ] = "DEF"
        result = build_features(matches)
        player = result[result["element"].eq(1)].reset_index(drop=True)
        self.assertEqual(player["position"].tolist(), ["DEF", "MID", "MID", "MID"])
        self.assertTrue(result.loc[result["element"].eq(2), "position"].eq("GK").all())
        self.assertTrue(player["deadline_source"].eq("estimated").all())
        self.assertEqual(player["prior_matches_3"].tolist(), [0, 0, 1, 2])
        self.assertTrue(player["xg_3"].iloc[:3].isna().all())
        self.assertEqual(player["xg_3"].iloc[3], 0.0)
        self.assertEqual(player["xg_count_3"].tolist(), [0, 0, 0, 1])
        self.assertTrue(player["xg_per90_3"].isna().all())
