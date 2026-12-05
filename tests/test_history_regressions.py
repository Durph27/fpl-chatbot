"""Regressions for MySQL historical results, stored predictions and manager units."""

import json
import unittest
from datetime import datetime
from unittest.mock import patch

from sqlalchemy import create_engine

from app.history import (
    get_predicted_points,
    historical_gameweeks,
    historical_player_stats,
)
from app.ingest_manager import calculate_free_transfers
from app.ml_data.schema import metadata
from app.tools import _normalize_money


class HistoryRegressions(unittest.TestCase):
    def test_season_minimum(self):
        result = historical_gameweeks("2024–25", limit=1)["results"]
        self.assertEqual(
            [(r["player"], r["gameweek"], r["total_points"]) for r in result],
            [("Harry Clarke", 9, -5)],
        )

    def test_double_gameweek(self):
        result = historical_gameweeks("2021-22", "Mohamed Salah", 26)["results"][0]
        self.assertEqual(result["total_points"], 28)
        self.assertEqual(len(result["matches"]), 2)

    def test_missing_scope(self):
        self.assertFalse(historical_gameweeks("2099-00", "Salah", 1)["found"])
        self.assertFalse(historical_gameweeks("2023-24", "Salah", 99)["found"])

    def test_player_typo_double_gameweek_and_missing_xg(self):
        result = historical_player_stats("Mohamad Sala", "2021/2022", 26)
        self.assertEqual(result["source"], "match_stats")
        self.assertTrue(result["found"])
        player = result["results"][0]
        self.assertEqual(player["player"], "Mohamed Salah")
        self.assertEqual(player["stats"]["total_points"], 28)
        self.assertIsNone(player["stats"]["expected_goals"])
        self.assertEqual(len(player["matches"]), 2)
        self.assertEqual(
            historical_player_stats("Mo Salah", "2021-22", 26)["results"][0]["player"],
            "Mohamed Salah",
        )
        json.dumps(result, allow_nan=False)

    def test_current_player_forecast_versions_and_no_fallback(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        seasons, master, players, predictions = (
            metadata.tables[name]
            for name in ("seasons", "players_master", "player_seasons", "predictions")
        )
        metadata.create_all(engine, tables=[seasons, master, players, predictions])
        with engine.begin() as conn:
            conn.execute(seasons.insert(), {"season": "2026-27", "is_current": True})
            conn.execute(
                master.insert(),
                {"player_key": "code:9", "display_name": "Erling Haaland"},
            )
            conn.execute(
                players.insert(),
                {
                    "season": "2026-27",
                    "element": 11,
                    "player_key": "code:9",
                    "display_name": "Erling Haaland",
                    "position": "FWD",
                    "team_name": "Man City",
                    "source": "api",
                    "is_manager": False,
                },
            )
            conn.execute(
                predictions.insert(),
                [
                    {
                        "season": "2026-27",
                        "gw": 15,
                        "element": 11,
                        "model_version": version,
                        "predicted_points": points,
                        "created_at": datetime(2026, 12, day),
                    }
                    for version, points, day in [("v1", 5.25, 3), ("v2", 7.0, 4)]
                ],
            )
        with patch("app.history.engine", engine):
            result = get_predicted_points("Haland", gw=15)
            self.assertEqual(result["model_version"], "v2")
            self.assertEqual(result["results"][0]["predicted_points"], 7.0)
            self.assertEqual(
                get_predicted_points(gw=15, model_version="v1")["results"][0][
                    "predicted_points"
                ],
                5.25,
            )
            self.assertFalse(get_predicted_points(gw=16)["found"])
            self.assertFalse(
                get_predicted_points(gw=15, model_version="missing")["found"]
            )
        json.dumps(result, allow_nan=False)

    def test_money_units(self):
        self.assertEqual(_normalize_money(100.5), 100.5)

    def test_wildcard_preserves_transfers(self):
        history = [{"event": gw, "event_transfers": 0} for gw in range(1, 5)]
        self.assertEqual(
            calculate_free_transfers(history, [{"event": 4, "name": "wildcard"}]), 3
        )

    def test_free_transfers_gw1_and_weekly_spend(self):
        # After GW1 (initial squad), manager receives 1 FT for GW2.
        self.assertEqual(
            calculate_free_transfers([{"event": 1, "event_transfers": 0}], []), 1
        )
        # Spending 1 transfer each GW from GW2 onward keeps 1 FT available.
        history = [
            {"event": 1, "event_transfers": 0},
            {"event": 2, "event_transfers": 1},
            {"event": 3, "event_transfers": 1},
        ]
        self.assertEqual(calculate_free_transfers(history, []), 1)


if __name__ == "__main__":
    unittest.main()
