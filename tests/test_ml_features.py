"""Check temporal feature eligibility and the public model input contract."""

from unittest import TestCase

import pandas as pd

from app.ml.features import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    SNAPSHOT_COLUMNS,
    TARGET_COLUMNS,
    adjust_xpts_for_availability,
    build_features,
    load_feature_splits,
    split_defcon_by_gameweek,
)
from app.ml_data.dataset import split_by_season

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
            "ict_index": 3.5,
            "threat": 4.0,
            "creativity": 2.0,
            "bps": 10,
            "goals_scored": int(element == 1 and minutes > 0),
            "assists": int(element == 3 and minutes > 0),
            "defensive_contribution": 0,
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
            "ict_index",
            "threat",
            "creativity",
            "bps",
            "goals_scored",
            "assists",
            "defensive_contribution",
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
        self.assertIn("base_points_6", BASE_FEATURE_COLUMNS)
        self.assertNotIn("points_6", BASE_FEATURE_COLUMNS)
        self.assertNotIn("defcon_rate_6", BASE_FEATURE_COLUMNS)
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

    def test_defcon_labels_use_season_and_position_and_preserve_negative_points(self):
        records = [
            ("2024-25", "DEF", 10, 6, 0, None),
            (SEASON, "DEF", 9, -1, 0, 0),
            (SEASON, "DEF", 10, 0, 2, 1),
            (SEASON, "MID", 11, 3, 0, 0),
            (SEASON, "MID", 12, 3, 2, 1),
            (SEASON, "FWD", 12, 3, 2, 1),
            (SEASON, "GK", 12, 6, 0, None),
            (SEASON, "DEF", None, 3, None, None),
            (SEASON, None, 12, 3, None, None),
        ]
        matches = []
        for fixture, (season, position, count, points, _, _) in enumerate(records, 1):
            rows = _fixture(season, fixture, fixture, "2025-09-01", points, 90, 0.0)
            rows[0].update(position=position, defensive_contribution=count)
            matches.extend(rows)
        result = build_features(pd.DataFrame(matches))
        players = result[result["element"].eq(1)].sort_values("fixture")
        for (_, _, _, points, defcon, flag), (_, row) in zip(
            records, players.iterrows()
        ):
            self.assertEqual(row["total_points"], points)
            if defcon is None:
                self.assertTrue(pd.isna(row["base_points"]))
                self.assertTrue(pd.isna(row["defcon_points"]))
            else:
                self.assertEqual(row["defcon_points"], defcon)
                self.assertEqual(row["base_points"], points - defcon)
            if flag is None:
                self.assertTrue(pd.isna(row["is_defcon"]))
            else:
                self.assertEqual(row["is_defcon"], flag)

    def test_rolling_goalkeeper_saves_per90_and_opponent_shot_proxy(self):
        matches = _matches()
        matches.loc[matches["fixture"].eq(2) & matches["element"].eq(2), "saves"] = 0
        matches.loc[
            matches["fixture"].eq(1) & matches["element"].eq(1),
            "defensive_contribution",
        ] = 12
        result = build_features(matches, _deadlines())
        target = result[result["fixture"].eq(4)].set_index("element")
        self.assertEqual(target.loc[2, "saves_per90_6"], 2.0)
        self.assertTrue(pd.isna(target.loc[1, "saves_per90_6"]))
        self.assertEqual(target.loc[2, "opponent_shots_on_target_proxy_6"], 1.5)
        self.assertEqual(target.loc[1, "base_points_6"], 0.0)
        self.assertEqual(target.loc[1, "defcon_rate_6"], 0.5)
        self.assertEqual(target.loc[1, "bps_6"], 10.0)

    def test_training_rejects_seasons_without_position_coverage(self):
        with self.assertRaisesRegex(ValueError, "2020-21"):
            load_feature_splits(first_season="2019-20")

    def test_fixed_holdout_and_live_seasons_remain_separate(self):
        rows = pd.DataFrame(
            {"season": ["2023-24", "2024-25", "2025-26", "2026-27", "2027-28"]}
        )
        splits = split_by_season(rows, "2024-25", "2025-26")
        self.assertEqual(splits["train"]["season"].tolist(), ["2023-24"])
        self.assertEqual(splits["validation"]["season"].tolist(), ["2024-25"])
        self.assertEqual(splits["test"]["season"].tolist(), ["2025-26"])
        self.assertEqual(splits["live"]["season"].tolist(), ["2026-27", "2027-28"])

    def test_defcon_has_its_own_seasons_and_gameweek_cutoff(self):
        rows = pd.DataFrame(
            [
                ("2024-25", 30, 0, "2025-03-30"),
                (SEASON, 1, 0, "2025-08-15"),
                (SEASON, 30, 1, "2026-03-20"),
                (SEASON, 30, 1, "2026-04-02"),
                (SEASON, 31, 0, "2026-04-01"),
                (SEASON, 38, 1, "2026-05-20"),
                (SEASON, 38, None, "2026-05-20"),
                ("2026-27", 1, 1, "2026-08-15"),
                ("2026-27", 1, None, "2026-08-15"),
                ("2027-28", 1, 1, "2027-08-15"),
            ],
            columns=["season", "gw", "is_defcon", "kickoff_time"],
        )
        rows["kickoff_time"] = pd.to_datetime(rows["kickoff_time"])
        rows["feature_cutoff"] = rows["kickoff_time"] - pd.Timedelta(hours=2)
        splits = split_defcon_by_gameweek(rows)
        self.assertEqual(splits["train"].index.tolist(), [1, 2])
        self.assertEqual(splits["validation"].index.tolist(), [4, 5])
        self.assertEqual(splits["test"].index.tolist(), [7])

    def test_snapshots_only_adjust_expected_points_after_prediction(self):
        self.assertTrue(set(SNAPSHOT_COLUMNS).isdisjoint(FEATURE_COLUMNS))
        self.assertTrue(set(SNAPSHOT_COLUMNS).isdisjoint(BASE_FEATURE_COLUMNS))
        context = pd.DataFrame(
            {
                "status": pd.array(
                    ["i", "s", "u", "n", "d", "d", "d", "a", None, "d"], dtype="string"
                ),
                "chance_of_playing_next_round": pd.array(
                    [25, 100, 75, 0, 75, 50, None, None, None, 150], dtype="Int64"
                ),
            },
            index=range(100, 110),
        )
        points = pd.Series([6.0] * len(context), index=context.index)
        points.loc[105] = -2.0
        adjusted = adjust_xpts_for_availability(points, context)
        self.assertEqual(
            adjusted.tolist(), [0.0, 0.0, 0.0, 0.0, 4.5, -1.0, 6.0, 6.0, 6.0, 6.0]
        )
        with self.assertRaisesRegex(ValueError, "same index"):
            adjust_xpts_for_availability(points, context[::-1])
