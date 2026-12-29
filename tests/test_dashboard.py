"""Local API tests. No participant artifacts are needed."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from app.backend.main import app, synthetic_frames


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_aggregates_only(self):
        response = self.client.get("/api/summary")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["assessments"], 318)
        self.assertEqual(result["pairs"], 244)
        self.assertLess(result["xai"]["extra_trees"]["r2"], 0)
        self.assertEqual(result["quality"]["predictors"], 161)
        for key in ("SubjectID", "cutoff_utc", "y_true", "2018-", "participant_splits"):
            self.assertNotIn(key, response.text)
        for path in ("/data/interim/phase13_replay.jsonl", "/api/participant/1", "/reports/"):
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_aggregate_failure(self):
        with patch("app.backend.main.load_report", side_effect=FileNotFoundError):
            self.assertEqual(self.client.get("/api/summary").status_code, 503)

    def test_synthetic_replay_boundaries(self):
        with self.client.websocket_connect("/api/replay") as ws:
            for minute in [0, 90, 239, 10]:
                ws.send_json({"minute": minute})
                packet = ws.receive_json()
                self.assertEqual(packet["source"], "synthetic")
                rows = packet["frames"]
                self.assertEqual([r["minute"] for r in rows], list(range(max(0, minute-59), minute+1)))
                self.assertTrue(all(r["prediction"] is None for r in rows))
                self.assertEqual(rows[-1]["status"], "abstained" if minute == 239 else "observed")
                self.assertNotIn("participant", rows[-1])
        self.assertEqual(synthetic_frames()[-1].reason, "unreliable_model")

    def test_disconnect_and_replay_recovery(self):
        cursor = {"minute": 93}
        with self.client.websocket_connect("/api/replay") as first:
            first.send_json(cursor)
            before = first.receive_json()
            first.close(code=1001)
        with self.client.websocket_connect("/api/replay") as resumed:
            resumed.send_text("{")
            self.assertIn("error", resumed.receive_json())
            resumed.send_json(cursor)
            self.assertEqual(resumed.receive_json(), before)
            resumed.send_json({"minute": 94})
            after = resumed.receive_json()["frames"]
            self.assertEqual(after[:-1], before["frames"][1:])
            self.assertEqual(after[-1]["minute"], 94)

    def test_bad_commands_and_cross_origin_rejected(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/api/replay", headers={"origin": "https://example.com"}):
                pass
        with self.client.websocket_connect("/api/replay") as ws:
            for payload in [{"minute": -1}, {"minute": 240}, {"minute": True}, {"minute": 2, "sid": 1}]:
                ws.send_json(payload)
                self.assertIn("error", ws.receive_json())
            ws.send_bytes(b"bad")
            self.assertIn("error", ws.receive_json())
            ws.send_text("{")
            self.assertIn("error", ws.receive_json())

    def test_wellness_and_sources(self):
        for payload in [{"q1": True}, {"q1": 11}, {"prediction": 10}]:
            self.assertEqual(self.client.post("/api/wellness", json=payload).status_code, 422)
        self.assertEqual(self.client.post("/api/wellness", json={}).json()[0]["status"], "abstained")
        result = self.client.post("/api/wellness", json={"q1": 4, "screen_work": True}).json()
        self.assertTrue(result[0]["source"].startswith("https://www.hse.gov.uk/"))
        self.assertTrue(result[1]["source"].startswith("https://www.nimh.nih.gov/"))
