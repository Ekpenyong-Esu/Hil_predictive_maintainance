"""
features.py
-----------
Feature engineering for the HIL predictive maintenance project.

The main function you call is:

    build_feature_matrix(df, window=60, sampling_rate=1.0)

It takes the raw sensor DataFrame (from generate_multiple_scenarios) and
returns a new DataFrame with 63 engineered features per row, ready for
machine learning models.

WHY DO WE NEED FEATURE ENGINEERING?
-------------------------------------
A single sensor reading (e.g. temperature = 42 °C) tells a model almost
nothing by itself. The model cannot tell whether that number is:
  - Rising or falling?        → rolling mean and rate-of-change tell it.
  - More erratic than usual?  → rolling standard deviation tells it.
  - Breaking a normal relationship with another sensor? → correlation tells it.
  - Shifting its frequency pattern? → spectral features tell it.

Feature engineering converts raw numbers into variables that answer those
questions directly, making the model's job much easier.

FOUR FEATURE GROUPS (63 features total):
-----------------------------------------
  1. Rolling features      — mean, std, min, max, rate-of-change per sensor
                             5 × 8 sensors = 40 features

  2. Cross-sensor corrs    — rolling Pearson correlation for 3 sensor pairs
                             = 3 features

  3. Spectral features     — dominant frequency and low-freq energy fraction
                             for vibration and torque
                             2 × 2 sensors = 4 features

  4. Statistical shape     — skewness and kurtosis per sensor
                             2 × 8 sensors = 16 features

                                              TOTAL:  63 features
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


# ── Column names for the 8 sensors (used throughout this module) ──────────────
SENSOR_COLS = [
    'temperature_C',
    'voltage_V',
    'current_A',
    'vibration_mm_s',
    'humidity_pct',
    'pressure_kPa',
    'noise_dB',
    'torque_Nm',
]


# =============================================================================
#  Main public function — call this from the notebook
# =============================================================================

def build_feature_matrix(df, window=60, sampling_rate=1.0):
    """
    Transform a raw sensor DataFrame into a feature matrix ready for ML.

    Each scenario is processed INDEPENDENTLY so that rolling windows never
    cross scenario boundaries (which would mix data from different runs).

    Args:
        df:            raw sensor DataFrame from generate_multiple_scenarios()
        window:        rolling window size in samples (default: 60 = 60 seconds
                       at 1 Hz). Must be ≥ 4 for spectral features to work.
        sampling_rate: samples per second (default: 1 Hz)

    Returns:
        pandas DataFrame with 63 engineered feature columns plus the original
        label columns: health_status, time_to_failure, scenario_id, scenario_type.

        The first `window` rows of each scenario are DROPPED because they do
        not have enough history to fill the rolling window reliably.
    """
    parts = []

    # Process each scenario separately
    for sid in sorted(df['scenario_id'].unique()):
        # Extract this scenario and reset its row index to start at 0
        scenario = df[df['scenario_id'] == sid].copy().reset_index(drop=True)

        # ── Compute the four feature groups ─────────────────────────────────
        rolling_feats  = compute_rolling_features(scenario, SENSOR_COLS, window)
        corr_feats     = compute_correlation_features(scenario, window)
        spectral_feats = compute_spectral_features(scenario, window, sampling_rate)
        stat_feats     = compute_stat_features(scenario, SENSOR_COLS, window)

        # Stick all feature columns side-by-side into one DataFrame
        features = pd.concat(
            [rolling_feats, corr_feats, spectral_feats, stat_feats],
            axis=1
        )

        # Carry over the label columns so we can split and evaluate later
        label_cols = ['health_status', 'time_to_failure', 'scenario_id', 'scenario_type']
        for col in label_cols:
            if col in scenario.columns:
                features[col] = scenario[col].values

        # Drop the first `window` rows — they have incomplete rolling history
        features = features.iloc[window:].reset_index(drop=True)

        parts.append(features)

    # Stack all processed scenarios back into one DataFrame
    result = pd.concat(parts, ignore_index=True)

    # Safety: remove any rows with NaN or infinite values that slipped through
    result = result.replace([np.inf, -np.inf], np.nan).dropna()

    print(f"Feature matrix shape: {result.shape[0]:,} rows × {result.shape[1]} columns")

    return result


# =============================================================================
#  Feature group 1 — Rolling / window-based features  (40 features)
# =============================================================================

def compute_rolling_features(df, sensor_cols, window=60):
    """
    Compute 5 rolling statistics for each of the 8 sensors.

    A rolling window slides across the signal one step at a time.
    At each position it looks back `window` samples and computes:

        <sensor>_mean  — average level in the window  (trend direction)
        <sensor>_std   — standard deviation in the window (erraticism / instability)
        <sensor>_min   — lowest value seen in the window
        <sensor>_max   — highest value seen in the window
        <sensor>_roc   — rate of change (current mean − mean `window` steps ago)

    Total output: 5 stats × 8 sensors = 40 columns.

    Args:
        df:          DataFrame with sensor columns
        sensor_cols: list of column names to process
        window:      rolling window size in samples

    Returns:
        DataFrame with 40 feature columns (same number of rows as df)
    """
    feature_dict = {}

    for col in sensor_cols:
        series  = df[col]
        rolling = series.rolling(window=window, min_periods=1)

        rolling_mean = rolling.mean()
        rolling_std  = rolling.std().fillna(0)
        rolling_min  = rolling.min()
        rolling_max  = rolling.max()

        # Rate of change: how much has the mean shifted over the last `window` steps?
        # shift(window) moves the series back by `window` positions.
        # bfill() fills the NaNs at the start with the first available value.
        roc = rolling_mean - rolling_mean.shift(window).bfill()

        feature_dict[f'{col}_mean'] = rolling_mean.values
        feature_dict[f'{col}_std']  = rolling_std.values
        feature_dict[f'{col}_min']  = rolling_min.values
        feature_dict[f'{col}_max']  = rolling_max.values
        feature_dict[f'{col}_roc']  = roc.values

    return pd.DataFrame(feature_dict, index=df.index)


# =============================================================================
#  Feature group 2 — Cross-sensor correlation features  (3 features)
# =============================================================================

def compute_correlation_features(df, window=60):
    """
    Compute rolling Pearson correlation for 3 physically meaningful sensor pairs.

    When the normal physical relationship between two sensors breaks down,
    it is often one of the earliest signs of a fault.

    The three pairs chosen and WHY:
        temperature ↔ voltage
            → normally negative (hot → lower voltage).
              When this weakens, thermal regulation may be failing.

        vibration ↔ noise_dB
            → very strongly positive (louder = vibrating more).
              When this weakens, mechanical coupling is breaking down.

        current ↔ torque
            → strongly positive (more current → more torque).
              When this weakens, there may be a motor or drive fault.

    Total output: 3 columns.

    Args:
        df:     DataFrame with sensor columns
        window: rolling window size in samples

    Returns:
        DataFrame with 3 correlation feature columns
    """
    pairs = [
        ('temperature_C',  'voltage_V',  'corr_temp_voltage'),
        ('vibration_mm_s', 'noise_dB',   'corr_vibr_noise'),
        ('current_A',      'torque_Nm',  'corr_curr_torque'),
    ]

    feature_dict = {}

    for col_a, col_b, name in pairs:
        feature_dict[name] = (
            df[col_a]
            .rolling(window=window, min_periods=2)
            .corr(df[col_b])
            .fillna(0)
            .values
        )

    return pd.DataFrame(feature_dict, index=df.index)


# =============================================================================
#  Feature group 3 — Spectral / frequency features  (4 features)
# =============================================================================

def compute_spectral_features(df, window=60, sampling_rate=1.0):
    """
    Compute two frequency-domain features for vibration and torque.

    Mechanical faults often shift the frequency content of a signal — sometimes
    hours before the change is visible in the raw signal amplitude. FFT (Fast
    Fourier Transform) converts a time-series window into a frequency spectrum.

    Two features per sensor:
        <sensor>_dom_freq    — the frequency (Hz) with the most energy.
                               A healthy machine has a stable dominant frequency;
                               bearing faults shift it.

        <sensor>_low_energy  — the fraction of total energy below 10 Hz.
                               Faults often push energy toward lower frequencies
                               as the system develops wobble or slows down.

    Sensors used: vibration_mm_s and torque_Nm (most mechanically sensitive).
    Total output: 2 features × 2 sensors = 4 columns.

    Args:
        df:            DataFrame with sensor columns
        window:        rolling window size in samples
        sampling_rate: samples per second (needed to convert FFT bins to Hz)

    Returns:
        DataFrame with 4 spectral feature columns
    """
    sensors_for_fft = ['vibration_mm_s', 'torque_Nm']
    feature_dict    = {}

    for col in sensors_for_fft:
        # Use pandas rolling().apply() to call our FFT helpers on each window.
        # raw=True passes window values as a numpy array (faster than a Series).
        feature_dict[f'{col}_dom_freq'] = (
            df[col]
            .rolling(window=window, min_periods=4)
            .apply(lambda v: _dominant_frequency(v, sampling_rate), raw=True)
            .fillna(0)
            .values
        )

        feature_dict[f'{col}_low_energy'] = (
            df[col]
            .rolling(window=window, min_periods=4)
            .apply(lambda v: _low_freq_energy(v, sampling_rate, cutoff_hz=10.0), raw=True)
            .fillna(0)
            .values
        )

    return pd.DataFrame(feature_dict, index=df.index)


def _dominant_frequency(values, sampling_rate):
    """
    Return the frequency (in Hz) that carries the most energy in the signal.

    Uses the Real FFT (rfft), which is the standard FFT for real-valued signals.
    The DC component (index 0, which is just the signal mean) is ignored because
    it doesn't carry useful frequency information.

    Args:
        values:        1-D numpy array of signal values (the window)
        sampling_rate: samples per second

    Returns:
        dominant frequency in Hz (float), or 0.0 if the window is too short
    """
    if len(values) < 4:
        return 0.0

    fft_magnitudes = np.abs(np.fft.rfft(values))
    frequencies    = np.fft.rfftfreq(len(values), d=1.0 / sampling_rate)

    # Skip index 0 (DC component) and find the index with the highest magnitude
    if len(fft_magnitudes) > 1:
        dominant_idx = np.argmax(fft_magnitudes[1:]) + 1
        return float(frequencies[dominant_idx])

    return 0.0


def _low_freq_energy(values, sampling_rate, cutoff_hz=10.0):
    """
    Return the fraction of total signal energy that lies below `cutoff_hz`.

    How to read the result:
        Near 1.0 → almost all energy is at low frequencies   (healthy-ish)
        dropping  → energy shifting toward higher frequencies  (warning sign)

    Args:
        values:        1-D numpy array of signal values (the window)
        sampling_rate: samples per second
        cutoff_hz:     frequency threshold in Hz (default: 10 Hz)

    Returns:
        fraction in [0, 1], or 0.0 if the window is too short or has no energy
    """
    if len(values) < 4:
        return 0.0

    power_spectrum = np.abs(np.fft.rfft(values)) ** 2   # energy = magnitude²
    frequencies    = np.fft.rfftfreq(len(values), d=1.0 / sampling_rate)

    total_power = power_spectrum.sum()
    if total_power == 0:
        return 0.0

    low_power = power_spectrum[frequencies < cutoff_hz].sum()
    return float(low_power / total_power)


# =============================================================================
#  Feature group 4 — Statistical shape features  (16 features)
# =============================================================================

def compute_stat_features(df, sensor_cols, window=60):
    """
    Compute skewness and kurtosis for each sensor over a rolling window.

    These two statistics describe the SHAPE of the signal distribution,
    not just its average or spread:

        <sensor>_skew  — asymmetry.
                         A healthy signal is roughly symmetric (skew ≈ 0).
                         A degrading signal develops a long tail (occasional
                         spikes in one direction) → |skew| grows.

        <sensor>_kurt  — peakedness.
                         Low kurtosis = flat distribution (smooth signal).
                         High kurtosis = very spiky signal with rare extremes.
                         Impending mechanical failures often produce sharp,
                         infrequent spikes → kurtosis rises before failure.

    Total output: 2 stats × 8 sensors = 16 columns.

    Args:
        df:          DataFrame with sensor columns
        sensor_cols: list of column names to process
        window:      rolling window size in samples

    Returns:
        DataFrame with 16 statistical shape feature columns
    """
    feature_dict = {}

    for col in sensor_cols:
        # scipy_stats.skew and .kurtosis work on numpy arrays (raw=True)
        feature_dict[f'{col}_skew'] = (
            df[col]
            .rolling(window=window, min_periods=3)
            .apply(scipy_stats.skew, raw=True)
            .fillna(0)
            .values
        )

        feature_dict[f'{col}_kurt'] = (
            df[col]
            .rolling(window=window, min_periods=3)
            .apply(scipy_stats.kurtosis, raw=True)
            .fillna(0)
            .values
        )

    return pd.DataFrame(feature_dict, index=df.index)
