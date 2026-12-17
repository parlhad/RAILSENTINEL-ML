# RAILSENTINEL ML — Technical Documentation

## 1. Problem and scope

Predictive maintenance aims to identify developing equipment problems before they become disruptive. This prototype monitors a railway air production unit, not the whole train. The input is recorded sensor history; output is decision support for a human engineer. It does not control equipment, predict exact failure time or guarantee safety.

## 2. Data contract

Source: UCI MetroPT-3, DOI 10.24432/C5VW3R, CC BY 4.0. 1,516,948 raw observations. Analog features: TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current. Digital features: COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level, Caudal_impulses. Digital values represent recorded binary states; physical meanings require domain confirmation. Timestamp is the chronological index.

Documented air leak events:

| ID | Start | End |
|---|---|---|
| F01 | 2020-04-18 00:00 | 2020-04-18 23:59 |
| F02 | 2020-05-29 23:30 | 2020-05-30 06:00 |
| F03 | 2020-06-05 10:00 | 2020-06-07 14:30 |
| F04 | 2020-07-15 14:30 | 2020-07-15 19:00 |

## 3. EDA and preprocessing

EDA examines distributions, missing values, correlations, outliers, sensor trends and timestamp gaps. The saved gap report identifies 363 gaps; absence of nulls in cleaned raw readings does not imply continuous coverage. TP3 and Reservoirs are strongly correlated; compressor state and pressure variables also exhibit strong relationships. Outliers may be useful operating or failure signals, so they are not indiscriminately removed.

Cleaning converts timestamps and numeric values, sorts observations, removes exact duplicates, rejects conflicting timestamps and flags invalid digital states. Expected sampling interval is inferred from the modal positive timestamp difference. Aggregate into left-closed, right-labeled five-minute windows. The label is the time the window completes. Analog means summarize readings; digital means represent recorded state-1 fractions. Coverage is observation count divided by expected count; require at least 80% and nonmissing aggregates. This is a row-count coverage proxy, not a guarantee of per-sensor completeness. Invalid windows are masked.

## 4. Feature engineering and targets

The designed feature set has 185 columns before constant-feature filtering: 15 current sensor values, 28 analog lags, 84 rolling statistics, 21 change/rate features, six domain interactions, 24 digital-state history features and seven calendar features. Lags are 5, 15, 30 and 60 minutes; rolling windows are 15, 30 and 60 minutes. Rolling mean, standard deviation, minimum and maximum describe local behavior. Domain features include pressure differences and temperature-current interaction. Calendar features include cyclic hour/day encodings. Calendar features can learn spurious event timing; assess ablation before industrial use.

Features use current completed and earlier windows only. Reindexing to a five-minute grid prevents a lag from silently jumping across gaps. Complete-case readiness requires valid, finite feature values. Constant and highly correlated features are inspected using training data. Some redundancy is retained for model-specific selection.

Regression targets are future five-minute sensor means at t+30 minutes (shift -6). Classification target is 1 if documented failure onset is within the next 24 hours, 0 otherwise; ongoing failures and incomplete end-of-record horizons are excluded. Class 0 is not certified healthy. Targets are purged when their horizon crosses train/validation/test boundaries. No future targets are supplied to inference.

## 5. Training and evaluation

Chronological splits: train before June 1, validation June 1–30, test July onward. Two documented events in training, one in validation, one in test. Many overlapping positive windows do not create independent failures. Random splitting would inflate performance through temporal dependence. EDA covered the full dataset, limiting blindness of the holdout.

Regression experiments include persistence, simple/multiple linear regression, polynomial regression, Ridge, Lasso, Random Forest, Gradient Boosting and XGBoost. Compare validation RMSE and report MAE, MSE and R². Persistence predicts the current reading at the future horizon. Pressure/current candidates were compared against persistence separately when generating missing final artifacts; the exact selected estimator names and aggregate scores must be checked in the local artifacts/reports.

Classification experiments cover dummy baseline, logistic regression, KNN, Gaussian NB, decision tree, Random Forest, SVM, Gradient Boosting and XGBoost (individual execution status should be checked locally). Use class weighting where supported; do not apply random SMOTE across time. Compare precision, recall, F1, ROC-AUC and average precision. Select a threshold on validation data. The deployed example uses 0.55. Scores are not calibrated failure probabilities. Evaluate event detection, warning lead time and false alert episodes as well as row-level metrics.

Clustering uses standardized sensor features, PCA and K-Means; hierarchical clustering and DBSCAN are exploratory comparisons. Cluster numbers are arbitrary identifiers. Use silhouette, inertia and other internal metrics as aids, not proof of physical regimes.

Anomaly detection uses reference behavior without documented imminent/ongoing failure, statistical deviation, Isolation Forest, novelty LOF, PCA reconstruction error and K-Means centroid distance. Convert raw scores into empirical reference percentiles with searchsorted / reference count; higher means more unusual. Compare detectors and equal-weight ensemble; threshold based on reference calibration quantile near 0.99. The deployed example selects Centroid_Distance. Reference data is not guaranteed healthy. LOF novelty scoring should be performed on unseen observations, not its own fitting rows.

## 6. Runtime architecture and output

`config.py` defines paths and horizons. `data_service.py` reads processed features and provides split-specific positions/history. `inference.py` loads saved models and applies their feature ordering and fitted transforms. `decision_engine.py` validates features, combines warnings and returns a JSON assessment. `main.py` exposes API routes. `dashboard/dashboard.py` requests and displays results. Models are loaded, not retrained, during inference.

For `/predict/100?split=validation`, the selected row represents 2020-06-01 08:20. Current readings 66.6833°C, 9.3693 bar, 2.8878 A; predicted at 08:50: 62.5967°C, 9.0133 bar, 1.0237 A. Failure score 0, threshold 0.55; anomaly score 0.3839137, threshold 0.9900004; cluster 0. Status NORMAL. These are predictions, not measured future outcomes.

Health indicator = 100 × (1 − clipped anomaly percentile). Example: 61.61/100. It is an inverse unusualness rank, not physical health, failure probability or lifespan. PCA reconstruction errors rank diagnostic features; this is not causal attribution or necessarily an explanation of the selected classifier/detector.

Decision logic:

| Failure warning | Persistent anomaly | Status |
|---|---|---|
| True | True | HIGH_RISK |
| True | False or unavailable | WARNING |
| False or unavailable | True | WARNING |
| False | False | NORMAL |
| Otherwise | | UNKNOWN |

Invalid feature rows return UNKNOWN. Persistent anomaly requires three consecutive five-minute warnings; reset across gaps or invalid data. Verify request-local history reconstruction or session isolation before multi-user deployment; a shared mutable monitor could make results depend on request order. Recommendations are fixed human-review rules, not autonomous safety actions.

## 7. Reproduction and testing

Follow README setup. Preserve exact package versions and feature order. Required artifacts: temperature, pressure, current, anomaly and operating_regime final Joblib files; failure artifact optional. If a forecast candidate loses to persistence, save a dictionary with model=None, features=[current sensor], model_name='Persistence Baseline', target and forecast_horizon='30min'. Otherwise save the selected trained candidate. Never silently rename unvalidated artifacts.

Verified locally: root, health, dataset, complete prediction, history, invalid position and invalid split integration tests; dashboard KPI, trend, detector and diagnostic rendering. Validation contains 8,640 five-minute positions, 6,883 feature-ready. Automatic playback not verified. Tests demonstrate software behavior, not predictive accuracy. Additional tests: missing features, nonfinite values, gap reset, repeated/out-of-order requests, threshold boundaries, artifact version mismatch and concurrent users.

## 8. Future work and limitations

Only one asset and four documented failures; no robust external generalization, calibrated risk or RUL estimate. Overlapping windows and temporal drift require event-aware validation. Complete-case filtering may exclude difficult periods. Compare models on common valid windows and report coverage. Add uncertainty intervals, event-level holdouts, independent equipment data, drift monitoring and domain review. For live deployment, build a causal streaming feature pipeline, secure API, isolate monitor state, validate latency and integrate human-reviewed alerts. Docker and cloud hosting are deferred.

## 9. Repository hygiene

Keep source, notebooks, small reports and documentation in Git. Exclude virtual environments, caches, secrets and large raw/processed data or models unless deliberately distributed with appropriate licensing and storage. Provide regeneration instructions or a trusted artifact release. Record exact model metrics from reports before making resume claims. Do not load untrusted pickle/Joblib files.
