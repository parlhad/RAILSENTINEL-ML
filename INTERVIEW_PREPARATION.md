# RAILSENTINEL ML — Interview Preparation

Use these answers as mental models, not memorized scripts. Distinguish implemented features, verified software behavior and unverified predictive performance.

## Opening pitch

I built an end-to-end predictive maintenance research prototype for a railway air production unit using MetroPT-3, which contains about 1.51 million observations from 15 sensors. I cleaned and aggregated time-series data into five-minute windows, engineered historical features and implemented regression, classification, clustering and anomaly detection. The system forecasts three sensor values 30 minutes ahead, generates experimental 24-hour air leak warnings and combines anomaly and failure signals into maintenance recommendations. I served the models through FastAPI and built a Streamlit historical replay dashboard. All seven API integration tests passed locally. The main limitation is that only four documented failures from one asset are available, so I treat it as a research prototype rather than a validated safety system.

## A. Project and business understanding

1. **Why this project?** It connects multiple ML tasks to a practical maintenance decision instead of stopping at a single prediction notebook.
2. **What is predictive maintenance?** Using equipment condition and historical patterns to anticipate maintenance needs, rather than servicing only on a fixed schedule or after breakdown.
3. **What equipment do you monitor?** A railway air production unit, not the entire train.
4. **Who uses it?** A maintenance engineer reviewing trends, warnings and diagnostic observations.
5. **What is the input?** A completed five-minute sensor window plus causal historical features, retrieved from a processed dataset by split and position.
6. **What is the output?** Three forecasts, failure warning score, anomaly score, regime ID, relative condition indicator, diagnostic rankings and a recommendation.
7. **Is it real-time?** No. It replays historical sensor data; a live streaming feature pipeline is future work.
8. **Does it predict exact failure time?** No. The classifier targets documented onset within 24 hours, not a specific time.
9. **Does it predict remaining useful life?** No. RUL needs suitable degradation and run-to-failure histories.
10. **Why use multiple models?** Forecasting, known-event warning and novel unusualness answer different questions. Clustering supplies operating context.
11. **What is the business value?** Prioritizing investigation and planning maintenance. Actual savings or downtime reduction have not been measured.
12. **What did you personally implement?** Describe the notebooks, model artifacts, API, dashboard and tests you actually ran; acknowledge AI assistance if asked.

## B. Dataset, EDA and preprocessing

13. **Where did the data come from?** UCI MetroPT-3, DOI 10.24432/C5VW3R, CC BY 4.0.
14. **How large is it?** 1,516,948 raw observations, 15 sensors, one asset, four documented air leaks.
15. **Analog versus digital?** Analog readings are numerical measurements; digital readings are binary recorded states.
16. **Name important sensors.** TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current; eight binary component-state signals.
17. **Why inspect timestamp gaps?** No null cells does not mean no missing observations. Time-series gaps break lag and rolling assumptions.
18. **What did EDA reveal?** 363 timestamp gaps in the saved report, strong pressure/state correlations and different outlier rates across methods.
19. **How handle duplicates?** Remove exact duplicate rows; investigate conflicting records at the same timestamp instead of silently choosing one.
20. **Why aggregate to five minutes?** Reduce noise and computational cost while retaining short-term trends. This may hide brief transients.
21. **What is window coverage?** Recorded count divided by expected count, with at least 80% and nonmissing aggregates required. It is a proxy, not a full per-sensor quality guarantee.
22. **Why infer sampling interval?** The modal positive timestamp difference estimates the usual cadence rather than relying blindly on metadata.
23. **Why right-label windows?** A feature at time t must only use measurements available by t.
24. **Why average binary sensors?** The mean gives the recorded fraction of state 1 in a window; it is not automatically a validated duty cycle.
25. **Why not remove all outliers?** They may be legitimate operating transitions or the anomalies we seek.
26. **IQR versus Z-score?** IQR uses quartiles and is more robust to extremes; Z-score measures deviation relative to mean and standard deviation.
27. **Pearson versus Spearman?** Pearson measures linear association; Spearman measures monotonic rank association.
28. **What is multicollinearity here?** Highly related pressure or derived features can destabilize linear coefficients. Regularization or feature selection can help.
29. **Why Parquet?** Efficient columnar storage, compression and typed data; suitable for repeated notebook and inference reads.
30. **What about missing windows?** Reindex to a regular grid, mask invalid windows and abstain when required features are unavailable.
31. **What is the drawback of complete-case filtering?** It can reduce coverage and bias evaluation toward easier, well-observed periods.

## C. Features, labels and leakage

32. **What features did you engineer?** Current readings, lags, rolling statistics, changes, rates, domain interactions, digital state fractions and calendar features.
33. **How many features?** The design has 185 before constant filtering; verify actual per-model counts in metadata/artifacts.
34. **What is a lag?** A past reading, e.g. lag 6 on a five-minute grid means 30 minutes earlier.
35. **What is a rolling mean?** Average over recent completed windows; rolling standard deviation measures local variability.
36. **Why use pressure differences?** Relationships between components can reveal operating behavior that absolute values alone miss.
37. **Why encode hour using sine/cosine?** Preserve cyclical proximity between midnight and late evening.
38. **Can calendar features hurt?** Yes. With few events they can memorize dates or schedules rather than equipment physics; use ablation.
39. **How construct regression labels?** Shift future sensor means six five-minute rows backward to align t with t+30 minutes.
40. **How construct classification labels?** Mark windows within 24 hours before documented failure onset as positive; exclude ongoing failures and incomplete future horizons.
41. **Does negative mean healthy?** No. It means no documented onset in the specified horizon.
42. **What is leakage?** Using information unavailable at prediction time or allowing evaluation information to influence fitting.
43. **How prevent future leakage?** Causal rolling/lag features, regular grid, training-only fitted transforms and target horizon purging at split boundaries.
44. **Why chronological split?** Random rows share overlapping histories and future operating context; chronological splits better simulate deployment.
45. **What are your split dates?** Before June 1 train, June validation, July onward test; two, one and one documented events respectively.
46. **Why purge targets near boundaries?** A training target must not use outcomes from validation; same principle for validation/test.
47. **Was the test completely blind?** No. Full-dataset EDA preceded splitting. Model selection should remain train/validation-only; independent data is needed for stronger claims.
48. **How would you cross-validate?** Expanding or rolling chronological folds with horizon-aware gaps and event-aware grouping; only two training events limits feasibility.
49. **Why not fit scaling before splitting?** It leaks future distribution information into model fitting.
50. **How select features?** Training-only constant/correlation inspection, regularization and model-specific selection; fit selectors within CV folds.

## D. Regression and forecasting

51. **Why regression?** Sensor targets are continuous numerical values.
52. **What is the forecast horizon?** 30 minutes, specifically the five-minute mean ending at t+30.
53. **What is persistence?** Predict the current sensor value as the future value. It is a strong baseline for autocorrelated series.
54. **Which models did you compare?** Linear, polynomial, Ridge, Lasso, Random Forest, Gradient Boosting and XGBoost against persistence.
55. **How does linear regression learn?** Fit coefficients minimizing squared residuals; regularized variants add penalties.
56. **Ridge versus Lasso?** L2 shrinks coefficients; L1 can set coefficients to zero.
57. **Why scale linear regularized models?** Penalties should not depend arbitrarily on feature units.
58. **Why polynomial features?** Capture nonlinear interactions; limit degree and feature count to avoid explosion and overfitting.
59. **Random Forest versus boosting?** Forest averages randomized trees; boosting adds sequential learners to improve the current objective.
60. **Why XGBoost?** Efficient regularized gradient boosting with nonlinear interactions and histogram training.
61. **MAE versus RMSE?** MAE averages absolute errors; RMSE penalizes large errors more strongly and retains target units.
62. **What is R²?** Relative squared-error improvement over predicting the evaluation mean; can be negative.
63. **Why not rely on MAPE?** Near-zero current readings make percentage errors unstable.
64. **How select a final model?** Compare validation RMSE against persistence on common eligible rows, then evaluate frozen choices on test.
65. **What if persistence wins?** Deploy persistence; complexity is not inherently better.
66. **What were the exact final RMSE values?** Read saved reports; do not invent them. The verified example is a forecast, not an aggregate metric.
67. **How interpret residuals?** Actual minus predicted; inspect bias, spread, autocorrelation and performance by operating regime.
68. **How quantify uncertainty?** Future work: time-aware conformal or quantile intervals with coverage checks by regime.
69. **Can you forecast several hours?** Not with the current fixed-horizon models without redesign and evaluation.

## E. Classification and failure warnings

70. **Why classification?** The label represents whether a documented onset occurs within a fixed horizon.
71. **Which classifiers?** Dummy, logistic regression, KNN, Gaussian NB, decision tree, RF, SVM, gradient boosting and XGBoost were in the experiment plan; confirm executed runs in local reports.
72. **How does logistic regression work?** Linear log-odds transformed by sigmoid; threshold the score for a class.
73. **KNN drawback?** Distance sensitivity, scaling needs and expensive inference on large high-dimensional data.
74. **Naive Bayes assumption?** Conditional independence of features given class; correlated sensor features can violate it.
75. **What is SVM?** A margin-based classifier; kernel variants capture nonlinear boundaries but can be costly.
76. **Why is accuracy misleading?** Rare failures allow a majority-negative model to score highly while missing every event.
77. **Precision?** TP/(TP+FP), fraction of warnings that are positive windows.
78. **Recall?** TP/(TP+FN), fraction of positive windows detected.
79. **F1?** Harmonic mean of precision and recall; does not explicitly encode operational costs.
80. **ROC-AUC versus average precision?** ROC-AUC measures ranking across positive/negative rates; AP summarizes precision-recall and is informative for rare positives.
81. **How address imbalance?** Class/sample weighting where supported, chronological evaluation and threshold tuning; avoid random oversampling across time.
82. **Why not SMOTE?** Synthetic interpolation can distort temporal relationships and physical sensor combinations; random resampling before splitting leaks information.
83. **What is the deployed threshold?** 0.55 in the verified response; warning if score >= threshold.
84. **Is score 0.8 an 80% failure probability?** Not necessarily. Class weighting and model calibration affect probability interpretation.
85. **How calibrate?** Use independent time-aware calibration data and reliability diagrams/Brier score; four events are insufficient for strong calibration claims.
86. **False positive versus false negative cost?** Unnecessary inspection versus missed developing failure; choose thresholds with engineers and explicit costs.
87. **What is event-level recall?** Fraction of evaluable documented events with at least one warning in their pre-onset horizon.
88. **What is lead time?** Time from first qualifying warning to documented onset.
89. **Why count false alert episodes?** Consecutive warnings may represent one maintenance interruption, not many independent incidents.
90. **What if no data before an event?** Mark it unevaluable, report coverage, do not silently count it as detected or missed.
91. **Why are four events a major limitation?** Thousands of overlapping windows do not supply thousands of independent failure examples.
92. **What if an unseen failure type occurs?** The classifier may miss it; anomaly detection can flag unusual behavior but cannot guarantee detection.

## F. Clustering, PCA and anomalies

93. **Why clustering?** Discover recurring operating patterns without labeled physical states.
94. **How does K-Means work?** Alternate nearest-centroid assignment and centroid updates to minimize within-cluster squared distance.
95. **How choose k?** Compare inertia and silhouette; use physical interpretability and stability too.
96. **What is silhouette?** Relative cohesion versus separation, from -1 to 1.
97. **Does cluster 0 mean idle?** No. Cluster IDs are arbitrary; profile sensor distributions and confirm with engineers.
98. **Hierarchical clustering versus K-Means?** Hierarchical builds a nested tree; K-Means partitions into k centroid groups.
99. **DBSCAN?** Density-based clustering with eps and min_samples; can label noise and find non-spherical clusters.
100. **Why not deploy DBSCAN directly?** Standard sklearn DBSCAN lacks a straightforward predict method for new rows; K-Means supports inference.
101. **What is PCA?** Orthogonal linear projections ordered by explained variance.
102. **Why scale before PCA?** Otherwise large-unit or high-variance sensors can dominate components.
103. **What does 95% variance mean?** Retain components explaining at least 95% of fitted variance, not 95% predictive accuracy.
104. **Can PCA remove useful failure signals?** Yes. Low-variance directions can carry important anomalies.
105. **What is reconstruction error?** Difference between standardized original features and inverse-transformed PCA approximation.
106. **How does Isolation Forest work?** Random splits isolate unusual points in fewer steps on average.
107. **How does LOF work?** Compare local density with neighbors; lower relative density suggests an outlier.
108. **Why novelty=True?** Enables scoring new observations; use unseen reference calibration/validation rows for novelty scoring.
109. **What is centroid distance?** Distance to the closest learned cluster center in transformed feature space.
110. **Which anomaly detector was deployed?** Centroid_Distance in the verified response.
111. **Why normalize detector scores?** Raw methods have different scales; empirical reference percentiles provide a common unusualness scale.
112. **How calculate percentile?** Count reference scores less than or equal to the current score, divide by reference size.
113. **What does 0.3839 mean?** About 38.39% of reference scores are at or below the current score; not a damage probability.
114. **How set anomaly threshold?** Reference calibration quantile near 0.99, compare detector behavior on validation.
115. **Does 99th percentile guarantee 1% future false alerts?** No. Distribution shift, ties and temporal dependence change future rates.
116. **How combine detectors?** Equal-weight average of normalized scores in the candidate ensemble; selected detector may be used instead.
117. **Why require persistence?** Three consecutive five-minute warnings reduce isolated transient alerts, at the cost of possible delay/missed brief anomalies.
118. **What happens across a data gap?** Reset persistence history; missing observations are not consecutive evidence.
119. **Anomaly versus failure?** Unusual behavior may be benign; a known failure can also resemble normal behavior.

## G. Explainability and decision engine

120. **How calculate health indicator?** 100 × (1 − clipped anomaly percentile).
121. **Is 61.61% of the asset healthy?** No. It is a relative normality indicator, not physical health or remaining lifespan.
122. **How is NORMAL determined?** Both failure warning and persistent anomaly warning are false; it is not a safety guarantee.
123. **When is HIGH_RISK assigned?** Both warnings are true.
124. **When is WARNING assigned?** Either warning is true, unless both are true.
125. **When is UNKNOWN assigned?** Invalid features or insufficient warning information when no warning is active.
126. **Why use rule-based decisions?** Transparent, auditable mapping from model signals to human review; no evidence supports a more complex decision policy yet.
127. **How generate diagnostics?** Rank feature-wise PCA reconstruction errors, show actual/reference values and standardized deviations.
128. **Are diagnostic features root causes?** No. They are associations supporting investigation, not causal proof.
129. **Does PCA error explain the classifier?** No. It explains reconstruction deviation, not necessarily why the classifier or selected centroid detector scored a row.
130. **What is permutation importance?** Measure score degradation after shuffling a feature; correlated features and time dependence complicate interpretation.
131. **What is SHAP?** Feature attribution based on cooperative-game contributions; not causal evidence. Verify which explainability reports actually ran.
132. **What if forecasts disagree with warnings?** Forecasts provide context; current status rules use failure and persistent anomaly warnings, not forecast changes directly.
133. **Why can NORMAL have health 61.61?** The condition indicator is continuous, whereas warning thresholds and persistence are discrete.
134. **What action does HIGH_RISK trigger?** Prioritize qualified maintenance assessment and established safety procedures, not automatic shutdown.

## H. Backend, frontend and testing

135. **Why FastAPI?** Separate inference from UI, expose JSON endpoints and automatic OpenAPI documentation.
136. **Why Streamlit?** Rapid interactive data dashboard in Python.
137. **How do they communicate?** HTTP GET requests using Requests; JSON response rendered as metrics, charts and tables.
138. **What happens on Next?** Request a new split-specific row position and run saved model inference, not training.
139. **What are the five endpoints?** Root, health, dataset, predict/{position}, history/{position}.
140. **What is Joblib?** Serialization of fitted Python objects; use trusted files and matching library versions.
141. **Why save feature names with models?** Enforce the same ordering and selection used during training.
142. **How handle missing final models?** Fail clearly for required artifacts; compare existing candidates with persistence and save the selected final artifact. Failure classifier is optional.
143. **What actual bug did you solve?** FastAPI failed because pressure_final.joblib and current_final.joblib were absent. Generated final artifacts after validation comparison, then restarted successfully.
144. **What if a feature is NaN or infinite?** Validate required fields and return UNKNOWN rather than force a prediction.
145. **What do HTTP 200, 404 and 422 mean?** Successful request, missing/invalid position in this API, and request validation failure respectively.
146. **Which tests passed?** Root, model availability, dataset, prediction, history, invalid position and invalid split.
147. **Do these tests prove accuracy?** No. They verify API behavior and response structure.
148. **What else should be tested?** Threshold equality, missing data, gaps, artifact mismatches, repeated/out-of-order requests, concurrent users and latency.
149. **What is a stateful monitor risk?** Shared history can mix requests or users. Reconstruct persistence from preceding windows or isolate state per stream.
150. **Is automatic replay verified?** No. Manual historical monitoring is demonstrated; playback timing remains to be verified.
151. **How deploy later?** Pin dependencies, package API/UI, supply trusted artifacts, configure service URL and resource limits, add health checks and secure access.
152. **Is it cloud deployed?** No. Local backend and frontend are working; deployment is deferred.
153. **How keep large files out of Git?** Ignore raw/processed datasets, environments and large model files; provide reproducible notebooks or trusted artifact releases.
154. **How monitor production drift?** Track feature distributions, coverage, alert rates and delayed outcomes by asset/regime; investigate changes before retraining.
155. **How secure the system?** Authentication, authorization, HTTPS, input validation, trusted artifacts, audit logs and no exposed secrets.

## I. Scenario and challenging follow-ups

156. **Risk score zero: can you guarantee safety?** No. It is an uncalibrated model score with limited training events.
157. **Anomaly score high but classifier low?** Investigate unusual behavior; a novel fault or benign transition is possible.
158. **Classifier high but anomaly low?** Known pre-failure pattern may not be globally unusual; review warning and sensor context.
159. **Temperature forecast drops: is that good?** Not automatically. Compare with operating regime, limits and actual subsequent observations.
160. **A sensor stops transmitting.** Mark affected features unavailable, abstain and reset persistence across gaps; investigate sensor connectivity.
161. **New railway asset has different normal pressure.** Do not assume transferability; validate domain shift, collect reference data and adapt under controlled evaluation.
162. **Training score high, validation score poor.** Suspect overfitting or temporal drift; simplify, regularize and inspect event-level performance.
163. **Validation score high but test poor.** Investigate event-specific memorization, distribution shift and repeated validation tuning; do not retune on test and claim independence.
164. **A manager demands 99% accuracy.** Clarify event recall, false alert burden, lead time and safety requirements instead of optimizing a misleading metric.
165. **How demonstrate ROI?** Compare maintenance costs, downtime, missed failures and false inspection costs against existing practice in a controlled pilot; no ROI claim yet.
166. **How would you improve with more data?** Collect independent assets and failures, validate by asset/event, calibrate scores, add uncertainty and streaming features.
167. **Why not deep learning?** Classical models are appropriate for structured features, limited events and modest hardware; deep models need justified data and evaluation.
168. **Would an LSTM help?** Possibly for sequence modeling, but compare against persistence and classical models on the same chronological holdout.
169. **How estimate RUL in future?** Collect degradation trajectories and failure/censoring outcomes; evaluate survival or RUL models by asset and time.
170. **Biggest limitation?** Four documented failures from one unit; predictive reliability and generalization remain uncertain despite a working application.
171. **Biggest learning?** A useful ML system requires data quality, causal features, appropriate evaluation, model serving and understandable decisions, not just a high score.
172. **What would you do differently?** Plan independent event/asset holdouts before EDA, verify per-sensor coverage, compare calendar ablation, isolate persistence state and record all final metrics.

## J. Practical whiteboard tasks

173. **Write a causal lag and rolling feature.** `df['lag6'] = df['Oil_temperature'].shift(6)`; `df['mean6'] = df['Oil_temperature'].rolling(6, min_periods=6).mean()` on a regular five-minute grid.
174. **Write a future target.** `df['target'] = df['Oil_temperature'].shift(-6)`; purge split-crossing targets.
175. **Write RMSE.** `np.sqrt(np.mean((y_true-y_pred)**2))` with aligned arrays.
176. **Write the warning rule.** `warning = score >= threshold` for failure; selected anomaly uses strict `>` in current inference.
177. **Write percentile normalization.** `np.searchsorted(sorted_reference, score, side='right') / len(sorted_reference)`; ensure nonempty reference.
178. **Write the health rule.** `100 * (1 - np.clip(anomaly_score, 0, 1))`.
179. **Write persistence logic.** Maintain three consecutive valid warnings; reset on missing data or non-five-minute timestamp difference; return unknown until sufficient history.
180. **Explain a request end to end.** UI selects position → API retrieves feature row → validates → models score → decision engine → JSON → dashboard.

## Before the interview: fill from actual local reports

- Exact selected temperature, pressure, current and failure model names: inspect final artifacts (`model_name`, or estimator type).
- Regression MAE/RMSE/R² per target, persistence comparison, validation/test distinction.
- Classification precision, recall, F1, AP, ROC-AUC, threshold and confusion matrix.
- Event detection, lead time, false alert episodes and coverage.
- Selected cluster count, PCA component count, anomaly detector and threshold.
- Training time, inference latency and artifact sizes if measured.

Do not present unverified numbers. A working API response at validation position 100 is a demonstration, not an evaluation score. Practice explaining the opening pitch, leakage prevention, four-event limitation, actual missing-artifact bug and distinction between anomaly score, health indicator and remaining useful life first.
