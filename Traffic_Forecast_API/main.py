"""FastAPI entry point for the I-94 one-hour traffic forecast."""
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from predict import FEATURE_NAMES, forecast_next_hour

DEFAULT_MODEL = Path(__file__).resolve().with_name("traffic_forecast.joblib")


def on_local_hour(value: datetime) -> datetime:
    if value.tzinfo is not None or value.minute or value.second or value.microsecond:
        raise ValueError("Use a local timestamp on the hour without a UTC offset.")
    return value


class Observation(BaseModel):
    timestamp: datetime
    vehicles: Annotated[int, Field(strict=True, ge=0)]

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        return on_local_hour(value)


class ForecastRequest(BaseModel):
    origin: datetime
    history: list[Observation]

    @field_validator("origin")
    @classmethod
    def validate_origin(cls, value: datetime) -> datetime:
        return on_local_hour(value)


class ForecastResponse(BaseModel):
    origin: datetime
    target_time: datetime
    predicted_vehicles: float


def create_app(model_path: Path = DEFAULT_MODEL) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not model_path.is_file():
            raise FileNotFoundError(f"Place the Colab model bundle at {model_path}")
        bundle = joblib.load(model_path)
        if bundle["horizon_hours"] != 1 or tuple(bundle["feature_names"]) != FEATURE_NAMES:
            raise ValueError("This API requires the one-hour model with the Colab feature order.")
        app.state.model = bundle["model"]
        yield

    app = FastAPI(title="I-94 Traffic Forecast", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "horizon_hours": 1}

    @app.post("/predict", response_model=ForecastResponse)
    def predict(body: ForecastRequest, request: Request) -> ForecastResponse:
        history = {item.timestamp: item.vehicles for item in body.history}
        if len(history) != len(body.history):
            raise HTTPException(422, "Provide one traffic count per timestamp.")
        try:
            target_time, count = forecast_next_hour(
                request.app.state.model, history, body.origin
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return ForecastResponse(
            origin=body.origin, target_time=target_time, predicted_vehicles=count
        )

    return app


app = create_app()

