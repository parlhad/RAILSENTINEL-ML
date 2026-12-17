import pandas as pd
import numpy as np

from collections import deque

from app.inference import (
    forecast_models,
    failure_model,
    anomaly_model,
    regime_model,
    generate_forecasts,
    predict_failure_risk,
    identify_operating_regime,
    detect_anomaly,
    generate_diagnostics
)


# ==========================================
# 1. PERSISTENT ANOMALY MONITOR
# ==========================================

class AnomalyMonitor:

    def __init__(self, windows=3):

        self.windows = windows

        self.history = deque(maxlen=windows)

        self.last_timestamp = None

    def update(self, timestamp, warning):

        timestamp = pd.Timestamp(timestamp)

        # Reset history when a data gap occurs

        if self.last_timestamp is not None:

            if (
                timestamp - self.last_timestamp
                != pd.Timedelta("5min")
            ):

                self.history.clear()

        self.last_timestamp = timestamp

        # Reset history for invalid observations

        if warning is None:

            self.history.clear()

            return None

        self.history.append(bool(warning))

        # Wait until enough observations are available

        if len(self.history) < self.windows:

            return None

        # Check consecutive anomaly warnings

        return all(self.history)


# ==========================================
# 2. EQUIPMENT HEALTH INDICATOR
# ==========================================

def calculate_health_indicator(anomaly_score):

    if anomaly_score is None:

        return None

    return round(
        float(
            100 * (1 - np.clip(anomaly_score, 0, 1))
        ),
        2
    )


# ==========================================
# 3. EQUIPMENT STATUS CLASSIFICATION
# ==========================================

def determine_status(
    failure_warning,
    anomaly_warning
):

    if (
        failure_warning is True
        and anomaly_warning is True
    ):

        return "HIGH_RISK"

    if (
        failure_warning is True
        or anomaly_warning is True
    ):

        return "WARNING"

    if (
        failure_warning is None
        or anomaly_warning is None
    ):

        return "UNKNOWN"

    return "NORMAL"


# ==========================================
# 4. MAINTENANCE RECOMMENDATIONS
# ==========================================

def generate_recommendation(status):

    recommendations = {

        "NORMAL": (
            "No model warning detected. "
            "Continue routine monitoring and maintenance."
        ),

        "WARNING": (
            "Review recent sensor trends and diagnostic "
            "observations. Request maintenance assessment."
        ),

        "HIGH_RISK": (
            "Prioritize qualified maintenance assessment "
            "and follow established safety procedures."
        ),

        "UNKNOWN": (
            "Verify sensor availability and model coverage. "
            "Insufficient information for a complete assessment."
        )
    }

    return recommendations[status]


# ==========================================
# 5. REQUIRED FEATURE VALIDATION
# ==========================================

def get_required_features():

    required_features = set(
        anomaly_model["features"]
        + regime_model["features"]
    )

    for artifact in forecast_models.values():

        required_features.update(
            artifact["features"]
        )

    if failure_model is not None:

        required_features.update(
            failure_model["features"]
        )

    # Current sensor readings for the dashboard

    required_features.update([
        "Oil_temperature",
        "Reservoirs",
        "Motor_current"
    ])

    return sorted(required_features)


REQUIRED_FEATURES = get_required_features()


def validate_observation(observation):

    if len(observation) != 1:

        return False

    if "features_ready" not in observation.columns:

        return False

    if not observation["features_ready"].eq(True).iloc[0]:

        return False

    if not all(
        col in observation.columns
        for col in REQUIRED_FEATURES
    ):

        return False

    try:

        values = observation[
            REQUIRED_FEATURES
        ].to_numpy(dtype=float)

        return bool(
            np.isfinite(values).all()
        )

    except (ValueError, TypeError):

        return False


# ==========================================
# 6. UNIFIED EQUIPMENT ANALYSIS
# ==========================================

def analyze_equipment(observation, monitor):

    if len(observation) != 1:

        raise ValueError(
            "Exactly one observation is required."
        )

    timestamp = observation.index[0]

    # --------------------------------------
    # Validate incoming observation
    # --------------------------------------

    valid = validate_observation(observation)

    if not valid:

        monitor.update(timestamp, None)

        return {

            "timestamp": str(timestamp),

            "data_valid": False,

            "status": "UNKNOWN",

            "health_indicator": None,

            "current_sensors": None,

            "forecasts_30min": None,

            "failure_prediction_24h": None,

            "anomaly_detection": None,

            "operating_regime": None,

            "diagnostics": [],

            "recommendation": generate_recommendation(
                "UNKNOWN"
            )
        }

    # --------------------------------------
    # Generate ML predictions
    # --------------------------------------

    forecasts = generate_forecasts(
        observation
    )

    failure = predict_failure_risk(
        observation
    )

    anomaly = detect_anomaly(
        observation
    )

    regime = identify_operating_regime(
        observation
    )

    # --------------------------------------
    # Check persistent anomaly
    # --------------------------------------

    persistent_warning = monitor.update(
        timestamp,
        anomaly["raw_warning"]
    )

    # --------------------------------------
    # Calculate health indicator
    # --------------------------------------

    health = calculate_health_indicator(
        anomaly["anomaly_score"]
    )

    # --------------------------------------
    # Determine final equipment status
    # --------------------------------------

    status = determine_status(
        failure["warning"],
        persistent_warning
    )

    # --------------------------------------
    # Generate diagnostic explanations
    # --------------------------------------

    diagnostics = generate_diagnostics(
        observation
    )

    # --------------------------------------
    # Return unified API response
    # --------------------------------------

    return {

        "timestamp": str(timestamp),

        "data_valid": True,

        "status": status,

        "health_indicator": health,

        "current_sensors": {

            "temperature": float(
                observation["Oil_temperature"].iloc[0]
            ),

            "pressure": float(
                observation["Reservoirs"].iloc[0]
            ),

            "current": float(
                observation["Motor_current"].iloc[0]
            )
        },

        "forecasts_30min": forecasts,

        "failure_prediction_24h": failure,

        "anomaly_detection": {

            **anomaly,

            "persistent_warning": persistent_warning
        },

        "operating_regime": regime,

        "diagnostics": diagnostics,

        "recommendation": generate_recommendation(
            status
        )
    }