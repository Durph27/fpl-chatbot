"""Protect seasonal FPL rules and the fixed-as-of xPts projection."""

from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.stats import poisson

from app.ml.expected_points import project_fixture_points
from app.ml.points_horizon import (
    WEEK_TOTALS,
    aggregate_gameweeks,
    horizon_totals,
    plan_gameweeks,
)
from app.ml.scoring_rules import RARE_EVENT_POINTS, actual_components
from app.ml.xpts import completed_at
from app.ml_data.schema import MATCH_KEY


class ExpectedPointsTests(TestCase):
    def test_scoring_follows_season_and_archived_player_events(self):
        defaults = dict(
            season="2026-27",
            position="DEF",
            minutes=60,
            goals_scored=0,
            assists=0,
            clean_sheets=1,
            goals_conceded=0,
            saves=0,
            bonus=0,
            defensive_contribution=10,
            **dict.fromkeys(RARE_EVENT_POINTS, 0),
        )
        rows = pd.DataFrame(
            [
                {
                    **defaults,
                    "season": "2023-24",
                    "position": "GKP",
                    "minutes": 59,
                    "goals_scored": 1,
                    "clean_sheets": 0,
                    "saves": 2,
                    "goals_conceded": 2,
                },
                {
                    **defaults,
                    "position": "GK",
                    "goals_scored": 1,
                    "saves": 6,
                    "penalties_saved": 1,
                    "bonus": 3,
                },
                defaults,
                {**defaults, "position": "MID", "defensive_contribution": 11},
                {**defaults, "position": "FWD", "defensive_contribution": 12},
                {
                    **defaults,
                    "minutes": 10,
                    "clean_sheets": 0,
                    "goals_conceded": 4,
                    "yellow_cards": 1,
                    "red_cards": 1,
                    "defensive_contribution": 0,
                },
            ]
        )
        self.assertEqual(
            actual_components(rows).sum(axis=1).tolist(), [6, 26, 8, 3, 4, -4]
        )

    def test_conceded_points_mix_minutes_red_cards_and_poisson_tails(self):
        rows = pd.DataFrame(
            {
                "season": ["2026-27", "2024-25"],
                "fixture": [1, 1],
                "element": [7, 7],
                "gw": [1, 1],
                "position": ["DEF", "FWD"],
                "minutes_if_short": [45, 45],
                "minutes_if_long": [60, 60],
                "opponent_expected_goals": [2.0, 2.0],
            }
        )
        event = rows[MATCH_KEY].assign(
            p_play=0.9,
            p_60=0.7,
            expected_goals=0.2,
            expected_fpl_assists=0.1,
            expected_save_points=0.6,
            expected_bonus=0.3,
            p_defcon=0.4,
        )
        rates = pd.DataFrame(0.0, index=rows.index, columns=list(RARE_EVENT_POINTS))
        rates["red_cards"] = np.log(2)
        points = project_fixture_points(rows, event, rates)
        self.assertAlmostEqual(points.at[0, "appearance_points"], 1.6)
        red_short, red_long = 1 - 2 ** (-0.5), 1 - 2 ** (-2 / 3)
        self.assertAlmostEqual(
            points.at[0, "clean_sheet_points"],
            4 * 0.7 * ((1 - red_long) * np.exp(-4 / 3) + red_long * np.exp(-2)),
        )
        thresholds = np.arange(1, 28, 2)
        loss = sum(
            weight
            * (
                (1 - red) * poisson.sf(thresholds, lam).sum()
                + red * poisson.sf(thresholds, 2).sum()
            )
            for weight, red, lam in ((0.2, red_short, 1), (0.7, red_long, 4 / 3))
        )
        self.assertAlmostEqual(points.at[0, "conceded_points"], -loss)
        self.assertEqual(
            points.loc[
                1,
                [
                    "save_points",
                    "defcon_points",
                    "clean_sheet_points",
                    "conceded_points",
                ],
            ].tolist(),
            [0, 0, 0, 0],
        )
        np.testing.assert_allclose(
            points["xpts_raw"], points.filter(regex="_points$").sum(axis=1)
        )

    def test_horizon_keeps_doubles_blanks_and_unresolved_fixtures_distinct(self):
        cutoff = pd.Timestamp("2026-01-01T10:00")
        first, second, later = pd.to_datetime(
            ["2026-01-02", "2026-01-09", "2026-01-16"]
        )
        schedule = pd.DataFrame(
            [
                (1, 1, first, first + pd.Timedelta("2h"), "A", "B"),
                (2, 1, first, first + pd.Timedelta(days=4), "A", "C"),
                (3, 2, second, second + pd.Timedelta("2h"), "B", "A"),
                (4, 3, later, pd.NaT, "C", "A"),
                (5, 3, later, later + pd.Timedelta("2h"), "B", "C"),
                (6, None, pd.NaT, pd.NaT, "C", "B"),
            ],
            columns=[
                "fixture",
                "gw",
                "deadline_time",
                "kickoff_time",
                "home_team",
                "away_team",
            ],
        ).assign(finished=False)
        deadlines = pd.DataFrame(
            {"gw": [1, 2, 3], "deadline_time": [first, second, later]}
        )
        weeks, targets, pending, unassigned = plan_gameweeks(
            schedule, deadlines, cutoff, 5
        )
        self.assertEqual(targets["fixture"].tolist(), [1, 2, 3, 5])
        roster = pd.DataFrame(
            {
                "season": "2026-27",
                "element": [10, 20, 30],
                "team_name": ["A", "B", "C"],
                "position": ["GK", "DEF", "MID"],
                "is_manager": False,
            }
        )
        fixtures = pd.DataFrame(
            {
                "season": "2026-27",
                "gw": [1, 1, 1, 1, 2, 2, 3, 3],
                "element": [10, 20, 10, 30, 20, 10, 20, 30],
            }
        ).assign(**dict.fromkeys(WEEK_TOTALS, 2.0))
        player_context = fixtures[["season", "gw", "element"]].assign(
            status=pd.NA, chance_of_playing_next_round=np.nan, snapshot_age_hours=np.nan
        )
        injured = player_context["element"].eq(10) & player_context["gw"].eq(1)
        player_context.loc[injured, "status"] = "d"
        player_context.loc[injured, "chance_of_playing_next_round"] = 50
        result, complete = aggregate_gameweeks(
            roster, weeks, fixtures, player_context, schedule, pending, unassigned
        )
        self.assertTrue(complete)
        week = result.set_index(["gw", "element"])
        self.assertEqual(week.at[(1, 10), "xpts_raw"], 4.0)
        self.assertEqual(week.at[(1, 10), "xpts_adjusted"], 2.0)
        self.assertEqual(week.at[(2, 10), "availability_factor"], 1)
        self.assertEqual(week.at[(2, 30), "schedule_status"], "unresolved")
        self.assertTrue(pd.isna(week.at[(2, 30), "xpts_raw"]))
        self.assertEqual(week.at[(3, 30), "schedule_status"], "partial")
        totals = horizon_totals(result, 5).set_index("element")
        self.assertFalse(totals.at[10, "complete_5gw"])
        self.assertEqual(totals.at[10, "xpts_5gw"], 4.0)
        blank, _ = aggregate_gameweeks(
            roster,
            weeks,
            fixtures,
            player_context,
            schedule,
            pending,
            unassigned.iloc[:0],
        )
        self.assertEqual(
            blank.set_index(["gw", "element"]).at[(2, 30), "xpts_adjusted"], 0
        )

    def test_later_results_cannot_enter_the_common_forecast_history(self):
        rows = pd.DataFrame(
            {
                "kickoff_time": pd.to_datetime(
                    ["2026-01-01T12:00", "2026-01-01T15:00", "2026-01-09T12:00"]
                ),
                "goals_scored": [1, 2, 3],
            }
        )
        cutoff = pd.Timestamp("2026-01-01T18:00")
        original = completed_at(rows, cutoff)
        self.assertEqual(original["goals_scored"].tolist(), [1])
        rows.loc[1:, "goals_scored"] = 8
        pd.testing.assert_frame_equal(original, completed_at(rows, cutoff))
