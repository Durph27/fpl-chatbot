"""Regressions for known duplicate fixtures and prediction-time cutoffs."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from app.ml_data.deadline_snapshots import WINDOW, snapshot_frame
from app.ml_data.import_csv import read_csv
from app.ml_data.players import identify_players


class TrainingDataTests(TestCase):
    def test_postponed_match_uses_final_round_and_double_round_keeps_both_fixtures(self):
        def match(fixture, gw, kickoff, home_score):
            return [
                {
                    "season": "2019-20", "element": element, "fixture": fixture,
                    "round": gw, "GW": gw, "name": f"Example_Player_{element}", "was_home": home,
                    "opponent_team": 11 if home else 1, "kickoff_time": kickoff,
                    "team_h_score": home_score, "team_a_score": 0 if home_score is not None else None,
                    "total_points": 2 if home_score is not None else 0, "minutes": 90,
                }
                for element, home in [(11, True), (12, False)]
            ]
        played = match(275, 39, "2020-06-17T19:15:00Z", 3)
        entries = [
            *match(275, 29, "2020-03-11T19:30:00Z", None),
            *played, played[0], *match(288, 39, "2020-06-22T19:15:00Z", 1),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "matches.csv"
            pd.DataFrame(entries).to_csv(path, index=False)
            rows = read_csv(path)
        self.assertEqual(len(rows), 4)
        self.assertEqual(set(rows["gw"]), {39})
        self.assertEqual(rows.loc[rows.element.eq(11), "fixture"].tolist(), [275, 288])
        self.assertEqual(rows.loc[rows.element.eq(11), "opponent_name"].tolist(), ["Man City"] * 2)

    def test_snapshot_must_be_taken_before_the_target_deadline(self):
        deadline = datetime(2026, 12, 12, 13, 30, tzinfo=UTC)
        boot = {
            "events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z"},
                       {"id": 15, "deadline_time": deadline.isoformat(), "is_next": True}],
            "elements": [{"id": 1, "code": 519, "ep_next": "3.2", "ep_this": "6.7"}],
        }
        self.assertIsNone(snapshot_frame(boot, deadline, "api", WINDOW))
        self.assertIsNone(snapshot_frame(boot, deadline - timedelta(hours=2), "api", WINDOW))
        snapshot = snapshot_frame(boot, deadline - timedelta(minutes=10), "api", WINDOW)
        self.assertEqual(snapshot.iloc[0][["season", "gw", "ep_next"]].tolist(), ["2026-27", 15, "3.2"])
        self.assertNotIn("ep_this", snapshot)

    def test_player_code_requires_minutes_as_well_as_name_and_points(self):
        players = pd.DataFrame([
            {"season": "2024-25", "element": 25, "display_name": "Test Spieler",
             "total_points": 11, "minutes": 450, "is_manager": False}
        ])
        aliases = pd.DataFrame([{"season": "2024-25", "element": 25, "name": "Tést_Spieler_25"}])
        live = pd.DataFrame([
            {"code": 577, "first_name": "Test", "second_name": "Spieler", "web_name": "Spieler"}
        ])
        past = pd.DataFrame([
            {"season_name": "2024/25", "element_code": 577, "total_points": 11, "minutes": 451}
        ])
        self.assertEqual(identify_players(players, aliases, live, past, {}).iloc[0]["player_key"],
                         "name:test spieler")
        past.loc[0, "minutes"] = 450
        self.assertEqual(identify_players(players, aliases, live, past, {}).iloc[0]["player_key"],
                         "code:577")
