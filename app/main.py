from typing import Literal

from fastapi import FastAPI, HTTPException, Query

from app.config import APP_NAME, APP_VERSION

from app.data_service import (
    get_dataset,
    get_dataset_info,
    get_observation,
    get_sensor_history
)

from app.inference import (
    anomaly_model,
    failure_model,
    forecast_models
)

from app.decision_engine import (
    AnomalyMonitor,
    analyze_equipment
)


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "Railway equipment predictive maintenance "
        "research prototype using MetroPT-3 data."
    )
)

Split = Literal["train", "validation", "test"]


@app.get("/")
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "mode": "Historical sensor replay",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "api": "healthy",
        "forecast_models": len(forecast_models),
        "anomaly_model": True,
        "failure_model": failure_model is not None
    }


@app.get("/dataset")
def dataset_info(split: Split = "validation"):

    return get_dataset_info(split)


@app.get("/predict/{position}")
def predict(
    position: int,
    split: Split = "validation"
):

    data = get_dataset(split)

    if position < 0 or position >= len(data):

        raise HTTPException(
            status_code=404,
            detail="Observation not found."
        )

    windows = anomaly_model["persistence_windows"]

    monitor = AnomalyMonitor(windows=windows)

    start = max(0, position - windows + 1)

    result = None

    for i in range(start, position + 1):

        observation = data.iloc[[i]]

        result = analyze_equipment(
            observation,
            monitor
        )

    return result


@app.get("/history/{position}")
def sensor_history(
    position: int,
    windows: int = Query(default=60, ge=1, le=288),
    split: Split = "validation"
):

    try:

        return get_sensor_history(
            position=position,
            windows=windows,
            split=split
        )

    except IndexError:

        raise HTTPException(
            status_code=404,
            detail="Observation not found."
        )