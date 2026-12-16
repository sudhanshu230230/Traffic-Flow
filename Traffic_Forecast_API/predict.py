"""Build a one-hour forecast from recorded local traffic hours."""
from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

HOUR = timedelta(hours=1)
FEATURE_NAMES = (
    "traffic_now",
    "traffic_1h_earlier",
    "traffic_previous_day",
    "traffic_previous_week",
    "mean_last_3h",
    "target_hour",
    "target_weekday",
    "target_month",
)


def forecast_next_hour(
    model, history: Mapping[datetime, int], origin: datetime
) -> tuple[datetime, float]:
    """Use the known count at origin and the same features as the Colab model."""
    traffic_now = history.get(origin)
    if traffic_now is None:
        raise ValueError("Provide the traffic count at the forecast origin.")

    target = origin + HOUR
    recent = [
        history.get(origin - 2 * HOUR, np.nan),
        history.get(origin - HOUR, np.nan),
        traffic_now,
    ]
    values = [
        traffic_now,
        history.get(origin - HOUR, np.nan),
        history.get(target - 24 * HOUR, np.nan),
        history.get(target - 168 * HOUR, np.nan),
        np.mean(recent),
        target.hour,
        target.weekday(),
        target.month,
    ]
    row = pd.DataFrame([values], columns=FEATURE_NAMES)
    prediction = max(0.0, float(model.predict(row)[0]))
    return target, prediction

