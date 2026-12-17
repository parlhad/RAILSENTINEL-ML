# RAILSENTINEL ML

**Explainable railway equipment predictive maintenance — an end-to-end machine learning research prototype.**

RAILSENTINEL ML uses historical measurements from a railway air production unit to forecast sensor values, identify unusual operating behavior, issue experimental early failure warnings and support maintenance decisions. It is a historical replay application, not a live railway control system.

## Features

- 30-minute forecasts of oil temperature, reservoir pressure and motor current.
- Experimental 24-hour warning of documented air leak onset.
- Operating regime discovery using K-Means and PCA.
- Statistical, Isolation Forest, LOF, PCA reconstruction and centroid-distance anomaly detection, with ensemble comparison.
- Relative condition indicator, diagnostic feature rankings and rule-based maintenance recommendations.
- FastAPI prediction service and interactive Streamlit dashboard.
- Seven API integration checks passed locally.

## Architecture

```mermaid
flowchart TD
 A[MetroPT-3 historical sensors] --> B[Cleaning and five-minute aggregation]
 B --> C[Causal feature engineering]
 C --> D[Saved ML models]
 D --> E[Forecasts, failure warnings, regimes and anomalies]
 E --> F[Decision engine and diagnostics]
 F --> G[FastAPI]
 G --> H[Streamlit historical replay]
```

## Dataset

[UCI MetroPT-3 Dataset](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2Bdataset), DOI: 10.24432/C5VW3R. CC BY 4.0. Approximately 1,516,948 observations, seven analog and eight digital sensors, one railway air production unit and four documented air leak events in 2020. Cite the original dataset when redistributing or adapting it.

Training: before June 1, 2020; validation: June; test: July onward. Features use historical and current completed windows. Targets crossing split boundaries are excluded. Full-dataset exploratory analysis preceded splitting, so the test period is not a completely blind exploratory holdout.

## Technology

Python 3.11, Pandas, NumPy, SciPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, PyArrow, Joblib, Jupyter, FastAPI, Uvicorn, Streamlit and Requests.

## Repository structure

```text
RAILSENTINALML/
  app/                 # config, data_service, inference, decision_engine, main
  dashboard/dashboard.py
  data/external/failure_events.csv
  data/processed/      # processed Parquet data and feature metadata
  models/              # candidate/final Joblib artifacts and decision configuration
  reports/             # EDA and model evaluation reports
  tests/test_api.py
  01_data_understanding and EDA.ipynb
  02_data_preprocessing.ipynb
  03_feature_engineering.ipynb
  04_regression.ipynb
  05_classification.ipynb
  06_clustering_pca.ipynb
  07_anomaly_detection.ipynb
  08_model_optimization.ipynb
  09_explainable_ai.ipynb
  10_decision_engine.ipynb
  README.md
  DOCUMENTATION.md
```

## Run locally

Use the existing working Python environment, or recreate it from a dependency snapshot generated on the working machine:

```powershell
python -m pip freeze > requirements.txt
```

On a new Windows machine, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Obtain the original dataset and run the notebooks in order if processed data and model artifacts are not supplied. The application requires `data/processed/ml_features.parquet` and `models/{temperature,pressure,current,anomaly,operating_regime}_final.joblib`. `failure_final.joblib` is optional in the inference module. Use matching library versions for serialized models. Only load trusted Joblib files. If pressure/current final artifacts are absent, compare the candidates with persistence on validation data and save the selected artifact (see technical documentation).

Terminal 1:

```powershell
python -m uvicorn app.main:app --port 8000
```

Terminal 2:

```powershell
python -m streamlit run dashboard/dashboard.py
```

Open http://localhost:8501 for the dashboard and http://127.0.0.1:8000/docs for API documentation. The dashboard uses `API_URL` (default `http://127.0.0.1:8000`).

## API

| GET route | Purpose |
|---|---|
| `/` | Application status |
| `/health` | Model availability |
| `/dataset?split=validation` | Dataset range and window counts |
| `/predict/100?split=validation` | Prediction and maintenance assessment |
| `/history/100?split=validation&windows=72` | Historical sensor readings |

Run integration tests while FastAPI is running:

```powershell
python tests/test_api.py
```

## Demonstrated result

Validation position 100, June 1, 2020 at 08:20: equipment status NORMAL (no model warning), relative condition indicator 61.61/100, failure score 0.0000 (threshold 0.55), anomaly score 0.3839 (threshold approximately 0.99), operating regime 0.

| Sensor | Observed | Forecast at 08:50 |
|---|---:|---:|
| Oil temperature (°C) | 66.68 | 62.60 |
| Reservoir pressure (bar) | 9.37 | 9.01 |
| Motor current (A) | 2.89 | 1.02 |

This is an example prediction, not an accuracy measurement. Consult saved evaluation reports for model metrics; numerical aggregate metrics are not asserted here.

## Limitations and status

Only four documented events from one unit; class imbalance, missing time windows, uncertain generalization and uncalibrated scores. The condition indicator is not physical health percentage or remaining useful life. Diagnostic rankings do not establish root cause. No live sensor integration, certified safety assessment or cloud deployment. Manual historical monitoring and seven API checks are verified; automatic playback and comprehensive model reliability are not verified.

See [technical documentation](DOCUMENTATION.md). Docker and cloud hosting are deferred.

## Attribution

MetroPT-3 dataset, UCI Machine Learning Repository, DOI 10.24432/C5VW3R (CC BY 4.0). Project code licensing should be selected by the repository owner; dataset licensing does not automatically license the project code.
