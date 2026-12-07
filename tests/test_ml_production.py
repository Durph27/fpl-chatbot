import unittest

import pandas as pd

from app.ml.production import _training_fingerprint


class ProductionFingerprintTests(unittest.TestCase):
    def test_match_corrections_change_fingerprint_and_future_schedule_does_not(self):
        kickoff = pd.Timestamp("2025-08-15 19:00:00")
        matches = pd.DataFrame(
            [
                {"season": "2025-26", "gw": 1, "fixture": 1, "element": element,
                 "kickoff_time": kickoff, "total_points": 2}
                for element in (1, 2)
            ]
        )
        fixtures = matches[["season", "fixture"]].drop_duplicates()
        deadlines = pd.DataFrame(
            [{"season": "2025-26", "gw": 1, "deadline_time": kickoff - pd.Timedelta(hours=2),
              "deadline_source": "events"}]
        )
        versions = ["events", "ensemble"]
        original = _training_fingerprint(matches, fixtures, deadlines, None, versions)
        upcoming = pd.concat(
            [deadlines, deadlines.assign(gw=2, deadline_time=kickoff + pd.Timedelta(days=7))]
        )
        self.assertEqual(
            original,
            _training_fingerprint(matches.iloc[::-1], fixtures, upcoming, None, versions),
        )
        corrected = matches.copy()
        corrected.loc[0, "total_points"] += 1
        self.assertNotEqual(
            original,
            _training_fingerprint(corrected, fixtures, upcoming, None, versions),
        )
