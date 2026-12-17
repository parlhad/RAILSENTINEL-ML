import pandas as pd
import numpy as np
import joblib

from app.config import MODEL_PATH


# ==========================================
# 1. LOAD TRAINED MODELS
# ==========================================

forecast_models = {
    name: joblib.load(
        MODEL_PATH / f"{name}_final.joblib"
    )
    for name in ["temperature", "pressure", "current"]
}

anomaly_model = joblib.load(
    MODEL_PATH / "anomaly_final.joblib"
)

regime_model = joblib.load(
    MODEL_PATH / "operating_regime_final.joblib"
)

failure_path = MODEL_PATH / "failure_final.joblib"

failure_model = (
    joblib.load(failure_path)
    if failure_path.exists()
    else None
)


# ==========================================
# 2. FORECASTING ENGINE
# ==========================================

def generate_forecasts(observation):

    forecasts = {}

    for name, artifact in forecast_models.items():

        X = observation[artifact["features"]]

        if artifact["model"] is None:
            prediction = X.iloc[0, 0]

        else:
            prediction = artifact["model"].predict(X)[0]

        forecasts[name] = round(float(prediction), 4)

    return forecasts


# ==========================================
# 3. FAILURE RISK PREDICTION
# ==========================================

def predict_failure_risk(observation):

    if failure_model is None:

        return {
            "available": False,
            "risk_score": None,
            "threshold": None,
            "warning": None
        }

    X = observation[failure_model["features"]]

    score = float(
        failure_model["model"].predict_proba(X)[0, 1]
    )

    threshold = failure_model["threshold"]

    return {
        "available": True,
        "risk_score": score,
        "threshold": float(threshold),
        "warning": bool(score >= threshold)
    }


# ==========================================
# 4. OPERATING REGIME IDENTIFICATION
# ==========================================

def identify_operating_regime(observation):

    X = observation[regime_model["features"]]

    scaled = regime_model["scaler"].transform(X)

    compressed = regime_model["pca"].transform(scaled)

    cluster = regime_model["model"].predict(
        compressed
    )[0]

    distance = regime_model["model"].transform(
        compressed
    ).min()

    return {
        "regime": int(cluster),
        "centroid_distance": float(distance)
    }


# ==========================================
# 5. ANOMALY DETECTION
# ==========================================

def detect_anomaly(observation):

    artifact = anomaly_model

    X = observation[artifact["features"]]

    scaled = artifact["scaler"].transform(X)

    compressed = artifact["pca"].transform(scaled)

    reconstructed = artifact["pca"].inverse_transform(
        compressed
    )

    raw_scores = {

        "Z_Score": np.abs(scaled).max(),

        "Isolation_Forest": (
            -artifact["isolation_forest"]
            .score_samples(scaled)[0]
        ),

        "LOF": (
            -artifact["lof"].score_samples(scaled)[0]
        ),

        "PCA_Error": np.mean(
            (scaled - reconstructed) ** 2
        ),

        "Centroid_Distance": (
            artifact["kmeans"]
            .transform(compressed).min()
        )
    }

    # Normalize detector scores

    scores = {}

    for name, value in raw_scores.items():

        reference = artifact[
            "reference_distributions"
        ][name]

        scores[name] = float(
            np.searchsorted(
                reference,
                value,
                side="right"
            ) / len(reference)
        )

    # Combined ensemble anomaly score

    scores["Ensemble"] = sum(
        scores[name] * weight
        for name, weight in
        artifact["ensemble_weights"].items()
    )

    # Use previously selected detector

    detector = artifact["selected_detector"]

    score = scores[detector]

    threshold = artifact["thresholds"][detector]

    return {
        "detector": detector,
        "anomaly_score": float(score),
        "threshold": float(threshold),
        "raw_warning": bool(score > threshold),
        "detector_scores": scores
    }


# ==========================================
# 6. DIAGNOSTIC EXPLANATIONS
# ==========================================

def generate_diagnostics(observation, top_n=3):

    features = anomaly_model["features"]

    X = observation[features]

    scaled = anomaly_model["scaler"].transform(X)

    compressed = anomaly_model["pca"].transform(
        scaled
    )

    reconstructed = anomaly_model["pca"].inverse_transform(
        compressed
    )

    errors = (scaled - reconstructed) ** 2

    indices = np.argsort(
        errors[0]
    )[::-1][:top_n]

    diagnostics = []

    for i in indices:

        deviation = float(scaled[0, i])

        diagnostics.append({

            "feature": features[i],

            "actual_value": float(
                X.iloc[0, i]
            ),

            "reference_mean": float(
                anomaly_model["scaler"].mean_[i]
            ),

            "standardized_deviation": round(
                deviation, 3
            ),

            "reconstruction_error": round(
                float(errors[0, i]), 4
            )
        })

    return diagnostics