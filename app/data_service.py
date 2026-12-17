import pandas as pd

from functools import lru_cache

from app.config import FEATURE_DATA_PATH


@lru_cache(maxsize=1)
def load_data():

    df = pd.read_parquet(FEATURE_DATA_PATH)

    df = df.sort_index()

    assert df.index.is_unique

    return df


def get_dataset(split="validation"):

    df = load_data()

    return df.loc[df["split"] == split]


def get_dataset_info(split="validation"):

    data = get_dataset(split)

    if data.empty:
        return {
            "split": split,
            "total_windows": 0
        }

    return {
        "split": split,
        "total_windows": len(data),

        "start_time": str(data.index.min()),

        "end_time": str(data.index.max()),

        "available_windows": int(
            data["features_ready"].sum()
        ),

        "window_minutes": 5
    }


def get_observation(position, split="validation"):

    data = get_dataset(split)

    if position < 0 or position >= len(data):

        raise IndexError(
            "Observation position is out of range."
        )

    return data.iloc[[position]]


def get_sensor_history(
    position,
    windows=60,
    split="validation"
):

    data = get_dataset(split)

    if position < 0 or position >= len(data):
        raise IndexError("Invalid observation position.")

    start = max(0, position - windows + 1)

    history = data.iloc[start:position + 1][[
        "Oil_temperature",
        "Reservoirs",
        "Motor_current"
    ]].copy()

    history = history.asfreq("5min")

    history.index.name = "timestamp"

    history = history.reset_index()

    history["timestamp"] = (
        history["timestamp"].astype(str)
    )

    history = history.astype(object).where(
        pd.notna(history), None
    )

    return history.to_dict(orient="records")