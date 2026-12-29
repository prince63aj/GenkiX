"""Phase 15 API and evidence boundary tests."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from app.backend.assessment_checks import validate_assessments
from app.backend.main import app
from fatigue.recommend.wellness_rules import WellnessContext, recommend


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.payload = dict(q1=5, q2="Worse", q3="Never", q4="Often")

    def test_synthetic_contract(self):
        report = validate_assessments(self.client)
        self.assertEqual(report["outcomes"], {"suggested": 5, "abstained": 2, "rejected": 17})

    def test_stateless_no_inference_or_sensor_access(self):
        with (patch("app.backend.main.synthetic_frames", side_effect=AssertionError),
              patch("app.backend.main.load_report", side_effect=AssertionError),
              patch("app.backend.main.recommend", wraps=recommend) as rules):
            result = self.client.post("/api/assessments", json=self.payload)
            rules.assert_called_once_with(WellnessContext(q1=5))
            other = self.payload | dict(q2="Better", q3="Always", q4="Regularly")
            self.assertEqual(result.json(), self.client.post("/api/assessments", json=other).json())
        self.assertNotIn("set-cookie", result.headers)
        self.assertIn(self.client.get("/api/assessments").status_code, (404, 405))
        self.assertEqual(self.client.get("/api/assessments/history").status_code, 404)

    def test_validation_does_not_echo_input(self):
        response = self.client.post("/api/assessments", content='{"q1":"private-marker"',
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("private-marker", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
