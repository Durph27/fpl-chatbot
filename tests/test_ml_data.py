"""Regression for the pre-deadline forecast capture cutoff."""

from datetime import UTC, datetime, timedelta
from unittest import TestCase

from app.ml_data.deadline_snapshots import WINDOW, snapshot_frame


class TrainingDataTests(TestCase):
    def test_snapshot_must_be_taken_before_the_target_deadline(self):
        deadline = datetime(2026, 12, 12, 13, 30, tzinfo=UTC)
        boot = {
            "events": [
                {"id": 1, "deadline_time": "2026-08-21T17:30:00Z"},
                {"id": 15, "deadline_time": deadline.isoformat(), "is_next": True},
            ],
            "elements": [{"id": 1, "code": 519, "ep_next": "3.2", "ep_this": "6.7"}],
        }
        self.assertIsNone(snapshot_frame(boot, deadline, "api", WINDOW))
        self.assertIsNone(
            snapshot_frame(boot, deadline - timedelta(hours=2), "api", WINDOW)
        )
        snapshot = snapshot_frame(boot, deadline - timedelta(minutes=10), "api", WINDOW)
        self.assertEqual(
            snapshot.iloc[0][["season", "gw", "ep_next"]].tolist(),
            ["2026-27", 15, "3.2"],
        )
        self.assertNotIn("ep_this", snapshot)
