"""Integration tests for published ML predictions, chatbot tools, and FastAPI endpoints."""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime

import pandas as pd
from fastapi.testclient import TestClient

from app.history import get_predicted_points
from app.ml.publish_predictions import aggregate_weekly_predictions
from app.ml.production import load_production
from app.server import app
from app.tools import compare_players, get_player_info, top_players


class MlIntegrationTests(unittest.TestCase):
    def test_aggregate_weekly_predictions_single_double_blank(self):
        roster = pd.DataFrame(
            [
                {"element": 1, "is_manager": False},
                {"element": 2, "is_manager": False},
                {"element": 3, "is_manager": False},
                {"element": 99, "is_manager": True},
            ]
        )
        fixture_preds = [
            {
                "gw": 12,
                "element": 1,
                "xpts_adjusted": 4.2,
                "p_play": 0.9,
                "p_haul_5_adjusted": 0.4,
                "p_haul_8_adjusted": 0.15,
                "p_haul_10_adjusted": 0.05,
            },
            # DGW player (2 matches in GW12)
            {
                "gw": 12,
                "element": 2,
                "xpts_adjusted": 3.5,
                "p_play": 0.8,
                "p_haul_5_adjusted": 0.3,
                "p_haul_8_adjusted": 0.1,
                "p_haul_10_adjusted": 0.05,
            },
            {
                "gw": 12,
                "element": 2,
                "xpts_adjusted": 4.5,
                "p_play": 0.9,
                "p_haul_5_adjusted": 0.5,
                "p_haul_8_adjusted": 0.2,
                "p_haul_10_adjusted": 0.1,
            },
        ]
        df = aggregate_weekly_predictions(
            fixture_preds,
            roster,
            season="2026-27",
            gameweeks=[12],
            model_version="xpts-ens-test",
            created_at=datetime(2026, 12, 7, 10, 0, 0),
        )
        self.assertEqual(len(df), 3)
        by_el = df.set_index("element").to_dict(orient="index")

        self.assertAlmostEqual(by_el[1]["predicted_points"], 4.2, places=4)
        self.assertAlmostEqual(by_el[1]["p_haul_5"], 0.4, places=4)

        # DGW sums xPts and combines binary probabilities
        self.assertAlmostEqual(by_el[2]["predicted_points"], 8.0, places=4)
        self.assertAlmostEqual(by_el[2]["p_play"], 1.0 - 0.2 * 0.1, places=4)
        self.assertAlmostEqual(by_el[2]["p_haul_5"], 1.0 - 0.7 * 0.5, places=4)
        self.assertAlmostEqual(by_el[2]["p_haul_8"], 1.0 - 0.9 * 0.8, places=4)
        self.assertAlmostEqual(by_el[2]["p_haul_10"], 1.0 - 0.95 * 0.9, places=4)
        self.assertLessEqual(by_el[2]["p_haul_10"], by_el[2]["p_haul_8"])
        self.assertLessEqual(by_el[2]["p_haul_8"], by_el[2]["p_haul_5"])

        # BGW player gets zeroes
        self.assertEqual(by_el[3]["predicted_points"], 0.0)
        self.assertEqual(by_el[3]["p_play"], 0.0)
        self.assertEqual(by_el[3]["p_haul_5"], 0.0)

    def test_published_predictions_and_chatbot_tools(self):
        preds = get_predicted_points(limit=5)
        self.assertTrue(preds["found"])
        self.assertGreater(preds["gameweek"], 0)
        production = load_production()
        if production:
            self.assertEqual(preds["model_version"], production["ensemble"]["model_version"])
        self.assertEqual(len(preds["results"]), 5)
        for row in preds["results"]:
            self.assertIsNotNone(row["ml_ep"])
            self.assertIsNotNone(row["p_haul_5"])
            self.assertIsNotNone(row["p_haul_8"])
            self.assertIsNotNone(row["p_haul_10"])
            self.assertLessEqual(row["p_haul_10"], row["p_haul_8"])
            self.assertLessEqual(row["p_haul_8"], row["p_haul_5"])
        json.dumps(preds, allow_nan=False)

        top = top_players(sort_by="ml_ep", limit=5)
        self.assertEqual(top["count"], 5)
        self.assertEqual(top["prediction_meta"]["gw"], preds["gameweek"])
        ml_vals = [p["ml_ep"] for p in top["players"]]
        self.assertTrue(all(v is not None for v in ml_vals))
        self.assertEqual(ml_vals, sorted(ml_vals, reverse=True))
        json.dumps(top, allow_nan=False)

        cuyper = get_player_info("De Cuyper")
        self.assertTrue(cuyper["found"])
        self.assertIsNotNone(cuyper["player"]["ml_ep"])
        self.assertEqual(cuyper["player"]["ml_gw"], preds["gameweek"])
        json.dumps(cuyper, allow_nan=False)

        cmp_res = compare_players(["Haaland", "De Cuyper"])
        self.assertEqual(len(cmp_res["compared_players"]), 2)
        for item in cmp_res["compared_players"]:
            self.assertIsNotNone(item["ml_ep"])
        json.dumps(cmp_res, allow_nan=False)

    def test_web_api_and_static_ml_ep(self):
        with TestClient(app) as client:
            resp = client.get("/api/players/top?sort_by=ml_ep&limit=10")
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertGreater(payload["prediction_meta"]["gw"], 0)
            players = payload["players"]
            self.assertEqual(len(players), 10)
            ml_eps = [p["ml_ep"] for p in players]
            self.assertTrue(all(v is not None for v in ml_eps))
            self.assertEqual(ml_eps, sorted(ml_eps, reverse=True))

            sample_id = players[0]["id"]
            hist = client.get(f"/api/players/{sample_id}/history")
            self.assertEqual(hist.status_code, 200)
            hist_player = hist.json()["player"]
            self.assertIsNotNone(hist_player["ml_ep"])
            self.assertEqual(hist_player["ml_gw"], payload["prediction_meta"]["gw"])

            index_html = client.get("/")
            self.assertEqual(index_html.status_code, 200)
            self.assertIn('value="ml_ep"', index_html.text)

            app_js = client.get("/static/app.js")
            self.assertEqual(app_js.status_code, 200)
            self.assertIn('key: "ml_ep"', app_js.text)


if __name__ == "__main__":
    unittest.main()
