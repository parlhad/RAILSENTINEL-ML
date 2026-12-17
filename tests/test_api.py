import requests

BASE_URL = "http://127.0.0.1:8000"


def test_root():

    response = requests.get(
        BASE_URL,
        timeout=60
    )

    assert response.status_code == 200

    assert response.json()["status"] == "running"

    print("PASS: Root endpoint")


def test_health():

    response = requests.get(
        f"{BASE_URL}/health",
        timeout=60
    )

    assert response.status_code == 200

    assert response.json()["forecast_models"] == 3

    print("PASS: Model availability")


def test_dataset():

    response = requests.get(
        f"{BASE_URL}/dataset",
        timeout=60
    )

    assert response.status_code == 200

    assert response.json()["total_windows"] > 0

    print("PASS: Dataset loading")


def test_prediction():

    response = requests.get(
        f"{BASE_URL}/predict/100",
        timeout=60
    )

    assert response.status_code == 200

    result = response.json()

    assert result["data_valid"] is True

    assert result["status"] in [
        "NORMAL",
        "WARNING",
        "HIGH_RISK",
        "UNKNOWN"
    ]

    assert 0 <= result["health_indicator"] <= 100

    assert len(result["forecasts_30min"]) == 3

    assert "anomaly_detection" in result

    assert "operating_regime" in result

    assert "recommendation" in result

    print("PASS: Complete ML prediction")


def test_history():

    response = requests.get(
        f"{BASE_URL}/history/100",
        timeout=60
    )

    assert response.status_code == 200

    history = response.json()

    assert len(history) > 0

    assert "timestamp" in history[0]

    assert "Oil_temperature" in history[0]

    print("PASS: Sensor history")


def test_invalid_position():

    response = requests.get(
        f"{BASE_URL}/predict/-1",
        timeout=60
    )

    assert response.status_code == 404

    print("PASS: Invalid position handling")


def test_invalid_split():

    response = requests.get(
        f"{BASE_URL}/dataset",
        params={"split": "invalid"},
        timeout=60
    )

    assert response.status_code == 422

    print("PASS: Invalid dataset handling")


if __name__ == "__main__":

    test_root()
    test_health()
    test_dataset()
    test_prediction()
    test_history()
    test_invalid_position()
    test_invalid_split()

    print("\nALL API TESTS PASSED")