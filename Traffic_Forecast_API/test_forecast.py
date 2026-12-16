"""Regression tests for the one-hour traffic forecast and its API."""
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from main import create_app
from predict import FEATURE_NAMES, forecast_next_hour

PROJECT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT / "traffic_forecast.joblib"


class RecordingModel:
    def predict(self, features):
        self.last_features = features.copy()
        return np.array([3500.0])


def load_example():
    return json.loads((PROJECT / "example_request.json").read_text(encoding="utf-8"))


def to_history(payload):
    return {
        datetime.fromisoformat(row["timestamp"]): row["vehicles"]
        for row in payload["history"]
    }


class ForecastFeatureTests(unittest.TestCase):
    def setUp(self):
        self.model = RecordingModel()
        self.payload = load_example()
        self.origin = datetime.fromisoformat(self.payload["origin"])
        self.history = to_history(self.payload)

    def test_historical_example_builds_the_expected_features(self):
        target, predicted = forecast_next_hour(self.model, self.history, self.origin)
        self.assertEqual(target, datetime(2018, 2, 4, 11))
        self.assertEqual(predicted, 3500.0)
        self.assertEqual(tuple(self.model.last_features.columns), FEATURE_NAMES)
        np.testing.assert_allclose(
            self.model.last_features.iloc[0].to_numpy(),
            [3225, 2449, 3838, 4065, (1857 + 2449 + 3225) / 3, 11, 6, 2],
        )

    def test_future_reading_leaves_forecast_features_unchanged(self):
        target, expected = forecast_next_hour(self.model, self.history, self.origin)
        original_features = self.model.last_features.copy()
        self.history[target] = 100000
        self.assertEqual(forecast_next_hour(self.model, self.history, self.origin), (target, expected))
        pd.testing.assert_frame_equal(self.model.last_features, original_features)

    def test_zero_at_origin_is_valid_and_older_gaps_stay_missing(self):
        forecast_next_hour(self.model, {self.origin: 0}, self.origin)
        row = self.model.last_features.iloc[0]
        self.assertEqual(row["traffic_now"], 0)
        missing = ["traffic_1h_earlier", "traffic_previous_day", "traffic_previous_week", "mean_last_3h"]
        self.assertTrue(row[missing].isna().all())


class ForecastApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        resources = ExitStack()
        cls.addClassCleanup(resources.close)
        temp = resources.enter_context(TemporaryDirectory())
        path = Path(temp) / "test-model.joblib"
        joblib.dump(
            {"model": RecordingModel(), "horizon_hours": 1, "feature_names": list(FEATURE_NAMES)},
            path,
        )
        cls.client = resources.enter_context(TestClient(create_app(path)))

    def test_health_and_sample_request(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        response = self.client.post("/predict", json=load_example())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["target_time"], "2018-02-04T11:00:00")
        self.assertEqual(response.json()["predicted_vehicles"], 3500.0)

    def test_origin_without_an_observation_is_rejected(self):
        payload = load_example()
        payload["history"] = payload["history"][:-1]
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("traffic count at the forecast origin", response.json()["detail"])

    def test_duplicate_hours_are_rejected(self):
        payload = load_example()
        payload["history"].append(payload["history"][0])
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422, response.text)

    @unittest.skipUnless(MODEL_PATH.is_file(), "Place traffic_forecast.joblib beside the test file.")
    def test_saved_model_matches_direct_forecast(self):
        payload = load_example()
        bundle = joblib.load(MODEL_PATH)
        target, expected = forecast_next_hour(
            bundle["model"], to_history(payload), datetime.fromisoformat(payload["origin"])
        )
        with TestClient(create_app(MODEL_PATH)) as client:
            response = client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["target_time"], target.isoformat())
        self.assertAlmostEqual(response.json()["predicted_vehicles"], expected)


if __name__ == "__main__":
    unittest.main()
