import os
import requests
import pandas as pd
import streamlit as st

from datetime import timedelta


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAILSENTINEL ML",
    page_icon="🚆",
    layout="wide"
)

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# ==========================================
# API CONNECTION
# ==========================================

def api_get(endpoint, params=None):

    response = requests.get(
        f"{API_URL}{endpoint}",
        params=params,
        timeout=60
    )

    response.raise_for_status()

    return response.json()


def format_value(value, decimals=2):

    if value is None:
        return "N/A"

    return f"{value:.{decimals}f}"


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("🚆 RAILSENTINEL ML")

st.caption(
    "Intelligent Railway Equipment "
    "Predictive Maintenance System"
)

st.info(
    "Historical sensor replay | MetroPT-3 Dataset | "
    "Machine Learning Research Prototype"
)


# ==========================================
# BACKEND CONNECTION CHECK
# ==========================================

try:

    health = api_get("/health")

except requests.RequestException as error:

    st.error("Unable to connect to FastAPI backend.")

    st.code(
        "python -m uvicorn app.main:app --port 8000"
    )

    st.caption(str(error))

    st.stop()


# ==========================================
# SIDEBAR CONTROLS
# ==========================================

st.sidebar.title("Monitoring Controls")

st.sidebar.success("Backend Connected")

split = st.sidebar.selectbox(
    "Dataset",
    ["validation", "test", "train"]
)

try:

    dataset = api_get(
        "/dataset",
        {"split": split}
    )

except requests.RequestException as error:

    st.error(str(error))
    st.stop()


total_windows = dataset["total_windows"]

if total_windows == 0:

    st.warning("No observations available.")
    st.stop()


if (
    "position" not in st.session_state
    or st.session_state.get("previous_split") != split
):

    st.session_state.position = min(
        100, total_windows - 1
    )

    st.session_state.previous_split = split


st.sidebar.caption(
    f"Total windows: {total_windows:,}"
)

st.sidebar.caption(
    f"Available windows: "
    f"{dataset['available_windows']:,}"
)

st.sidebar.caption(
    f"Start: {dataset['start_time']}"
)

st.sidebar.caption(
    f"End: {dataset['end_time']}"
)


# ==========================================
# HISTORICAL REPLAY CONTROLS
# ==========================================

col1, col2 = st.sidebar.columns(2)

if col1.button("Previous"):

    st.session_state.position = max(
        0,
        st.session_state.position - 1
    )

if col2.button("Next"):

    st.session_state.position = min(
        total_windows - 1,
        st.session_state.position + 1
    )

if "next_position" in st.session_state:

    st.session_state.position = min(
        st.session_state.pop("next_position"),
        total_windows - 1
    )

st.sidebar.number_input(
    "Observation position",
    min_value=0,
    max_value=total_windows - 1,
    step=1,
    key="position"
)

history_windows = st.sidebar.selectbox(
    "Sensor history",
    [12, 36, 72, 144, 288],
    index=2,
    format_func=lambda x: f"{x * 5 / 60:g} hours"
)

auto_play = st.sidebar.toggle(
    "Automatic replay",
    value=False
)

replay_speed = st.sidebar.selectbox(
    "Replay interval",
    [2, 5, 10],
    index=1,
    format_func=lambda x: f"{x} seconds"
)

st.sidebar.divider()

st.sidebar.caption(
    "Forecast horizon: 30 minutes"
)

st.sidebar.caption(
    "Failure warning horizon: 24 hours"
)

st.sidebar.caption(
    "Sensor window: 5 minutes"
)


# ==========================================
# MONITORING DASHBOARD
# ==========================================

@st.fragment(
    run_every=(
        timedelta(seconds=replay_speed)
        if auto_play else None
    )
)
def monitoring_dashboard():

    position = st.session_state.position

    try:

        result = api_get(
            f"/predict/{position}",
            {"split": split}
        )

        history = api_get(
            f"/history/{position}",
            {
                "split": split,
                "windows": history_windows
            }
        )

    except requests.RequestException as error:

        st.error(
            f"API request failed: {error}"
        )

        return


    # ======================================
    # EQUIPMENT STATUS
    # ======================================

    st.subheader("Equipment Monitoring")

    st.caption(
        f"Observation {position:,} / "
        f"{total_windows - 1:,} | "
        f"{result['timestamp']}"
    )

    status = result["status"]

    status_messages = {

        "NORMAL": "NORMAL — No model warning detected",

        "WARNING": "WARNING — Maintenance review recommended",

        "HIGH_RISK": "HIGH RISK — Prioritize maintenance assessment",

        "UNKNOWN": "UNKNOWN — Insufficient monitoring information"
    }

    message = status_messages.get(
        status, status
    )

    if status == "NORMAL":
        st.success(message)

    elif status == "WARNING":
        st.warning(message)

    elif status == "HIGH_RISK":
        st.error(message)

    else:
        st.info(message)


    # ======================================
    # SENSOR HISTORY
    # ======================================

    history_df = pd.DataFrame(history)

    if not history_df.empty:

        history_df["timestamp"] = pd.to_datetime(
            history_df["timestamp"]
        )

        history_df = history_df.set_index(
            "timestamp"
        ).sort_index()


    if not result["data_valid"]:

        st.warning(
            "Insufficient sensor features for prediction."
        )

        st.write(result["recommendation"])

        if not history_df.empty:
            st.line_chart(history_df)

    else:

        # ==================================
        # EXTRACT MODEL OUTPUTS
        # ==================================

        failure = (
            result["failure_prediction_24h"] or {}
        )

        anomaly = (
            result["anomaly_detection"] or {}
        )

        regime = (
            result["operating_regime"] or {}
        )

        sensors = result["current_sensors"]

        forecasts = result["forecasts_30min"]


        # ==================================
        # KPI METRICS
        # ==================================

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Health Indicator",
            format_value(
                result["health_indicator"]
            )
        )

        c2.metric(
            "Failure Risk Score",
            format_value(
                failure.get("risk_score"), 4
            )
        )

        c3.metric(
            "Anomaly Score",
            format_value(
                anomaly.get("anomaly_score"), 4
            )
        )

        c4.metric(
            "Operating Regime",
            regime.get("regime", "N/A")
        )

        st.caption(
            "Health indicator represents relative normality. "
            "Risk and anomaly scores are not calibrated "
            "failure probabilities."
        )

        st.divider()


        # ==================================
        # SENSOR FORECASTS
        # ==================================

        st.subheader(
            "30-Minute Sensor Forecasts"
        )

        sensor_config = [

            (
                "Oil Temperature",
                "temperature",
                "°C"
            ),

            (
                "Reservoir Pressure",
                "pressure",
                "bar"
            ),

            (
                "Motor Current",
                "current",
                "A"
            )
        ]

        columns = st.columns(3)

        for column, (label, key, unit) in zip(
            columns, sensor_config
        ):

            actual = sensors[key]

            predicted = forecasts[key]

            difference = predicted - actual

            with column:

                st.metric(
                    f"{label} Forecast",
                    f"{predicted:.2f} {unit}",
                    delta=f"{difference:+.2f} {unit}",
                    delta_color="off"
                )

                st.caption(
                    f"Current: {actual:.2f} {unit}"
                )


        # ==================================
        # SENSOR TREND CHARTS
        # ==================================

        st.subheader("Historical Sensor Trends")

        tab1, tab2, tab3 = st.tabs([
            "Oil Temperature",
            "Reservoir Pressure",
            "Motor Current"
        ])

        chart_config = [

            (
                tab1,
                "Oil_temperature",
                "temperature"
            ),

            (
                tab2,
                "Reservoirs",
                "pressure"
            ),

            (
                tab3,
                "Motor_current",
                "current"
            )
        ]

        for tab, sensor, forecast_key in chart_config:

            with tab:

                if not history_df.empty:

                    chart = history_df[
                        [sensor]
                    ].rename(
                        columns={sensor: "Observed"}
                    )

                    chart["Forecast"] = float("nan")

                    timestamp = pd.Timestamp(
                        result["timestamp"]
                    )

                    future = timestamp + pd.Timedelta(
                        minutes=30
                    )

                    chart.loc[
                        timestamp, "Forecast"
                    ] = sensors[forecast_key]

                    chart.loc[
                        future, "Forecast"
                    ] = forecasts[forecast_key]

                    st.line_chart(
                        chart.sort_index()
                    )


        # ==================================
        # FAILURE AND ANOMALY MONITORING
        # ==================================

        st.divider()

        st.subheader(
            "Failure and Anomaly Monitoring"
        )

        left, right = st.columns(2)

        with left:

            st.markdown("#### Failure Prediction")

            if failure.get("available"):

                st.write(
                    "Risk score:",
                    format_value(
                        failure["risk_score"], 4
                    )
                )

                st.write(
                    "Warning threshold:",
                    failure["threshold"]
                )

                if failure["warning"]:
                    st.warning("Failure warning active")

                else:
                    st.success("No failure warning")

            else:
                st.info("Classifier unavailable")


        with right:

            st.markdown("#### Anomaly Detection")

            st.write(
                "Selected detector:",
                anomaly.get("detector")
            )

            st.write(
                "Threshold:",
                format_value(
                    anomaly.get("threshold"), 4
                )
            )

            persistent = anomaly.get(
                "persistent_warning"
            )

            if persistent is True:
                st.warning("Persistent anomaly detected")

            elif persistent is False:
                st.success("No persistent anomaly")

            else:
                st.info("Insufficient consecutive windows")

            if anomaly.get("raw_warning"):
                st.warning("Current window is anomalous")


        # ==================================
        # INDIVIDUAL DETECTOR SCORES
        # ==================================

        detector_scores = anomaly.get(
            "detector_scores", {}
        )

        if detector_scores:

            st.markdown("#### Anomaly Detector Scores")

            detector_df = pd.DataFrame({

                "Detector": list(
                    detector_scores.keys()
                ),

                "Score": list(
                    detector_scores.values()
                )
            })

            st.bar_chart(
                detector_df.set_index("Detector")
            )


        # ==================================
        # EXPLAINABLE AI
        # ==================================

        st.divider()

        st.subheader("Diagnostic Explanations")

        diagnostics = pd.DataFrame(
            result.get("diagnostics", [])
        )

        if not diagnostics.empty:

            st.dataframe(
                diagnostics.round(4),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Diagnostic features are ranked by "
                "PCA reconstruction error. These are "
                "supporting observations, not confirmed "
                "physical causes of failure."
            )


        # ==================================
        # MAINTENANCE RECOMMENDATION
        # ==================================

        st.subheader(
            "Maintenance Recommendation"
        )

        st.info(
            result["recommendation"]
        )


    # ======================================
    # RAW API RESPONSE
    # ======================================

    with st.expander("View Complete API Response"):

        st.json(result)


    # ======================================
    # AUTOMATIC REPLAY
    # ======================================

    if (
        auto_play
        and position < total_windows - 1
    ):

        st.session_state.next_position = (
            position + 1
        )
        st.rerun()

    elif auto_play:

        st.caption("End of historical replay.")


# Apply replay position before rendering widgets
# on the next full application rerun.

monitoring_dashboard()


st.divider()

st.caption(
    "RAILSENTINEL ML | MetroPT-3 Dataset | "
    "Research prototype — not a certified "
    "railway safety system."
)