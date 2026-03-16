# Predictive Maintenance for HIL Systems — Project TODO

> **Author:** Ekpenyong Esu Ekpenyong
> **Goal:** Predict component failures in Hardware-in-the-Loop (HIL) systems
> 24–72 hours in advance using machine learning on multi-sensor data.

---

## Project Framing (Write this up as your introduction / report section)

- [ ] **Business / Real-life Problem**
  - HIL systems run continuously in automotive labs for software validation
  - Unexpected failures → delayed product releases + expensive emergency repairs
  - Current approach is *reactive* (fix after failure) or *scheduled* (fixed intervals)
  - Neither approach prevents surprise failures or optimises maintenance costs

- [ ] **Aim / Hypothesis**
  - Aim: Build a framework that predicts HIL failures 24–72 hours before they happen
  - Hypothesis: *Sensor signals (temperature, voltage, vibration, etc.) carry early
    degradation signatures that machine learning models can detect well before a
    human technician would notice anything wrong.*
  - Success criterion: ≥ 85 % classification accuracy on unseen failure scenarios

- [ ] **Dataset Details** (document this in your report)
  - Source: Synthetic multi-sensor data generated with `HIl_Data_Generator/`
  - Sensors: Temperature (°C), Voltage (V), Current (A), Vibration (mm/s),
    Humidity (% RH), Pressure (kPa), Acoustic Noise (dB), Torque (Nm)
  - Scenarios: Healthy, Degrading, Failing (8 scenarios × 5 000 samples = 40 000 rows)
  - Labels: `health_status` (healthy / degrading / failed), `time_to_failure`
  - Physical couplings present: temp↔voltage, temp↔current, vibration↔noise,
    current↔torque (makes it realistic, not just random numbers)

- [ ] **Algorithms / Techniques to use** (decide and justify in your report)
  - Feature engineering: rolling statistics, spectral features, cross-sensor correlations
  - Anomaly detection: Isolation Forest (unsupervised early-warning layer)
  - Classification: Random Forest (interpretable, good on tabular data)
  - Temporal modelling: LSTM (captures how signals change over time sequences)
  - Ensemble: combine RF + LSTM predictions for final output
  - Transfer learning: fine-tune synthetic-trained model on real data later

---

## Phase 1 — Synthetic Data Generation ✅ (Mostly done)

- [x] Write sensor data generator (`HIl_Data_Generator/`)
- [x] Split generator into separate modules (signal_utils, sensors, dataset, visualizer)
- [x] Generate dataset with healthy / degrading / failing scenarios
- [x] Save dataset to `hil_synthetic_sensor_data.csv`
- [x] Visualise sensor signals coloured by health status
- [ ] **Write a short data summary** — print/save:
  - Row counts per `health_status` and `scenario_type`
  - Min, max, mean for each sensor column
  - Confirm there are no NaN values (`df.isnull().sum()`)
- [ ] **Plot correlation heatmap** — show which sensors are correlated with each other
- [ ] **Plot degradation curves** — show how each sensor changes as failure approaches
  (x-axis: time_to_failure, y-axis: sensor value, one plot per sensor)

---

## Phase 2 — Feature Engineering

> Goal: Turn raw sensor readings into features that better represent the *pattern
> of change* rather than just the current value.

- [ ] **Create `feature_engineering/` folder** with a `features.py` file

- [ ] **Rolling / window-based features** (use a sliding window, e.g. 60 samples)
  - [ ] Rolling mean for each sensor (trend)
  - [ ] Rolling standard deviation for each sensor (variability / instability)
  - [ ] Rolling min and max (range of variation)
  - [ ] Rate of change (difference between current and previous window mean)

- [ ] **Cross-sensor correlation features**
  - [ ] Rolling correlation between temperature and voltage
  - [ ] Rolling correlation between vibration and noise
  - [ ] Rolling correlation between current and torque

- [ ] **Spectral / frequency features** (use FFT on each window)
  - [ ] Dominant frequency for vibration
  - [ ] Spectral energy in low-frequency band (< 10 Hz) for vibration and torque

- [ ] **Statistical features per window**
  - [ ] Skewness (asymmetry of the distribution)
  - [ ] Kurtosis (how peaked or heavy-tailed the signal is — spikes up during faults)

- [ ] **Validate feature pipeline**
  - [ ] No NaN or infinite values after feature extraction
  - [ ] Plot feature values split by health_status to confirm they are discriminative
  - [ ] Save feature DataFrame to `hil_features.csv`

---

## Phase 3 — Model Development

> Build models in order: start simple (Random Forest), then add complexity (LSTM,
> Isolation Forest). Each step has its own script inside a `models/` folder.

- [ ] **Create `models/` folder**

### 3a — Anomaly Detection (Isolation Forest)
> Unsupervised — does not need labels. Acts as an early-warning layer.

- [ ] Train Isolation Forest on *healthy* samples only
- [ ] Score all samples and flag anomalies (contamination ≈ 0.05–0.1)
- [ ] Evaluate: what % of degrading/failed samples are flagged?
- [ ] Save model to `models/isolation_forest.pkl`
- [ ] Plot anomaly scores over time for a failing scenario

### 3b — Failure Classification (Random Forest)
> Supervised — predicts `health_status` (healthy / degrading / failed).

- [ ] Split data: 70 % train, 15 % validation, 15 % test
  - ⚠️ Split by `scenario_id`, NOT by row — otherwise future data leaks into training
- [ ] Train Random Forest classifier on feature-engineered data
- [ ] Evaluate on test set:
  - [ ] Accuracy, Precision, Recall, F1-score (per class)
  - [ ] Confusion matrix
- [ ] Plot feature importance — which sensors/features matter most?
- [ ] Save model to `models/random_forest.pkl`
- [ ] Target: ≥ 85 % accuracy

### 3c — Time-to-Failure Regression (Random Forest Regressor)
> Predict *how many samples* until failure. Useful for scheduling maintenance.

- [ ] Use only degrading + failing rows where `time_to_failure >= 0`
- [ ] Train Random Forest Regressor to predict `time_to_failure`
- [ ] Evaluate: MAE (mean absolute error), RMSE
- [ ] Save model to `models/ttf_regressor.pkl`

### 3d — Temporal Model (LSTM)
> Captures patterns across time sequences, not just a single snapshot.

- [ ] Reshape data into sequences (e.g. 60 time steps → predict next label)
- [ ] Build LSTM model using TensorFlow / Keras:
  - Input layer (sequence length × number of features)
  - 1–2 LSTM layers
  - Dense output layer (softmax for classification)
- [ ] Train with early stopping to avoid overfitting
- [ ] Evaluate with same metrics as Random Forest
- [ ] Compare LSTM vs Random Forest accuracy side by side
- [ ] Save model to `models/lstm_model.keras`

### 3e — Ensemble (combine RF + LSTM)
> Average or stack predictions from both models for a final, more robust output.

- [ ] Average class probabilities from RF and LSTM
- [ ] Evaluate ensemble accuracy vs individual models
- [ ] Record which approach performs best in your report

---

## Phase 4 — Real Data Collection & Validation
> Only if real HIL data becomes available. Can be skipped for the initial submission.

- [ ] Define what data to collect from real HIL systems (same 8 sensors)
- [ ] Write a data collection script / configuration
- [ ] Apply the *same* feature engineering pipeline to real data
- [ ] Fine-tune the pre-trained synthetic model with a small amount of real data
  (transfer learning — only retrain the final layers)
- [ ] Compare performance: synthetic-only model vs fine-tuned model
- [ ] Document how many real failure examples were needed (target: 5–10)

---

## Reporting & Presentation

- [ ] **Introduction** — Business problem, why HIL, why predictive vs reactive maintenance
- [ ] **Aim & Hypothesis** — State clearly what you are trying to prove
- [ ] **Dataset section** — Describe synthetic data, sensors, scenarios, labels
- [ ] **EDA section** — Correlation heatmap, degradation curves, class distribution
- [ ] **Feature Engineering section** — List features extracted and justify each
- [ ] **Model section** — For each model: describe, train, evaluate, and compare
- [ ] **Results table** — Accuracy / F1 / MAE for each model, side by side
- [ ] **Conclusion** — Did the hypothesis hold? What would you do differently?
- [ ] **Future Work** — Real data collection, deployment, edge cases

---

## Suggested Folder Structure When Complete

```
Data_Science_Project/
    TODO.md                          ← this file
    hil_synthetic_sensor_data.csv    ← raw generated data
    hil_features.csv                 ← feature-engineered data
    hil_sensor_visualization.png     ← EDA plot

    HIl_Data_Generator/              ← Phase 1 (done)
        main.py
        generator/
            signal_utils.py
            sensors.py
            dataset.py
            visualizer.py

    feature_engineering/             ← Phase 2
        features.py
        eda.py                       ← correlation heatmap, degradation plots

    models/                          ← Phase 3
        train_isolation_forest.py
        train_random_forest.py
        train_lstm.py
        ensemble.py
        isolation_forest.pkl
        random_forest.pkl
        lstm_model.keras
```
