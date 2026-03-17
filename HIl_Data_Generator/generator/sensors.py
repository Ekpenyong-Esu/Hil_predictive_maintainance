"""
sensors.py
----------
This module contains one function per physical sensor.

Each function generates a realistic time-series signal for that sensor.
The functions are called in a specific order (inside dataset.py) because
some sensors physically depend on others:

    Step 1 → generate_temperature()          (no dependencies)
    Step 2 → generate_voltage(temperature)   (drops when temp is high)
    Step 3 → generate_current(temp, voltage) (rises when voltage drops)
    Step 4 → generate_vibration(temperature) (rises when temp is high)
    Step 5 → generate_humidity(temperature)  (small temp effect)
    Step 6 → generate_pressure(temperature)  (small temp effect)
    Step 7 → generate_noise_level(vibration, temperature)  (strong vibration link)
    Step 8 → generate_torque(current, temperature)         (strong current link)

These physical couplings create realistic sensor correlations:
    temperature ↔ voltage   → negative correlation  (~-0.65)
    vibration   ↔ noise_dB  → very strong positive  (~+0.99)
    current     ↔ torque    → strong positive        (~+0.87)
"""

import numpy as np
from .signal_utils import add_noise, add_drift, add_cyclic_pattern, add_degradation


# =============================================================================
#  Sensor 1 — Temperature
# =============================================================================

def generate_temperature(num_samples, time, sampling_rate=1.0,
                         failure_point=None, scenario_type='healthy'):
    """
    Generate temperature readings in degrees Celsius (°C).

    Healthy range: 33–37 °C with a slow daily warm/cool cycle.
    During degradation: temperature rises progressively (electronics
    overheat as cooling becomes less effective).

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values (in seconds)
        sampling_rate: samples per second (default: 1 Hz)
        failure_point: sample index where failure occurs (None = healthy)
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of temperature values in °C
    """
    # Start with a flat base reading at 37 °C (warmer baseline)
    base = np.full(num_samples, 37.0)

    # Add a realistic daily cycle: ±1.5 °C warmer/cooler over 24 hours
    signal = add_cyclic_pattern(base, period=24 * 3600 * sampling_rate, amplitude=1.5)

    # Add small random sensor noise (real sensors are never perfectly smooth)
    signal = add_noise(signal, noise_level=0.03)

    # Add a slow upward drift — electronics warm up slightly over time
    signal = add_drift(signal, drift_rate=0.00005)

    # If this scenario has a failure, add accelerating heat build-up (~+12 °C at peak)
    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=0.42)

    return signal


# =============================================================================
#  Sensor 2 — Voltage
# =============================================================================

def generate_voltage(num_samples, time, sampling_rate=1.0,
                     temperature=None, failure_point=None, scenario_type='healthy'):
    """
    Generate supply voltage readings in Volts (V).

    Healthy range: 23–25 V.
    Physical coupling: when temperature rises, voltage dips slightly.
    This is because electronic components become less efficient in the heat,
    creating the expected negative correlation (~-0.65) with temperature.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        temperature:   temperature array (used for physical coupling)
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of voltage values in V
    """
    # Start at 24 V nominal supply
    base = np.full(num_samples, 24.0)

    # Physical coupling: voltage dips −0.08 V for every °C above 35 °C
    if temperature is not None:
        base = base + (-0.08 * (temperature - 35.0))

    signal = add_noise(base, noise_level=0.01)
    signal = add_drift(signal, drift_rate=0.000005)

    # During degradation, voltage drops more aggressively (~−1 V at peak)
    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=-0.41)

    return signal


# =============================================================================
#  Sensor 3 — Current
# =============================================================================

def generate_current(num_samples, time, sampling_rate=1.0,
                     temperature=None, voltage=None,
                     failure_point=None, scenario_type='healthy'):
    """
    Generate current draw readings in Amperes (A).

    Healthy range: 2.5–3.5 A.
    Physical couplings:
      - Higher temperatures increase resistance → slightly more current.
      - Lower voltage causes the system to draw more current to maintain power.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        temperature:   temperature array
        voltage:       voltage array
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of current values in A
    """
    # Start at 3.5 A nominal draw
    base = np.full(num_samples, 3.5)

    # More heat → higher resistance → slightly more current
    if temperature is not None:
        base = base + 0.04 * (temperature - 37.0)

    # Lower voltage → more current (to maintain constant power: P = V × I)
    if voltage is not None:
        base = base + 0.05 * (24.0 - voltage)

    signal = add_noise(base, noise_level=0.05)

    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=0.20)

    return signal


# =============================================================================
#  Sensor 4 — Vibration
# =============================================================================

def generate_vibration(num_samples, time, sampling_rate=1.0,
                       temperature=None, failure_point=None, scenario_type='healthy'):
    """
    Generate vibration readings in mm/s (millimetres per second).

    Healthy range: 0.7–1.3 mm/s (fans and drives running normally,
    ISO 10816 Class I 'satisfactory' band).
    Physical coupling: heat causes materials to expand, increasing
    mechanical tension and slightly raising vibration.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        temperature:   temperature array
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of vibration values in mm/s
    """
    # Start at 1.0 mm/s nominal
    base = np.full(num_samples, 1.0)

    # Small temperature coupling — hotter systems vibrate slightly more
    if temperature is not None:
        base = base + 0.005 * (temperature - 37.0)

    signal = add_noise(base, noise_level=0.10)

    # Vibration increases significantly when bearings or drives degrade (~+10 mm/s at peak)
    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=5.0)

    return signal


# =============================================================================
#  Sensor 5 — Humidity
# =============================================================================

def generate_humidity(num_samples, time, sampling_rate=1.0,
                      temperature=None, failure_point=None, scenario_type='healthy'):
    """
    Generate relative humidity readings in percent (% RH).

    Healthy range: 38–44 % RH.
    Physical coupling: higher temperatures slightly dry the air inside
    the enclosure.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        temperature:   temperature array
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of humidity values in %
    """
    # Start at 41 % nominal
    base = np.full(num_samples, 41.0)

    # Slightly drier when hotter
    if temperature is not None:
        base = base - 0.1 * (temperature - 35.0)

    signal = add_noise(base, noise_level=0.03)

    # Add a slow 12-hour humidity cycle (enclosure heating/cooling throughout the day)
    signal = add_cyclic_pattern(signal, period=12 * 3600 * sampling_rate, amplitude=1.0)

    # Humidity rises as cooling systems fail (~+14 % RH at peak, reaching ~55 % RH).
    # Rate 0.5 keeps the ceiling below the condensation risk zone (~60 % RH).
    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=0.5)

    return signal


# =============================================================================
#  Sensor 6 — Pressure
# =============================================================================

def generate_pressure(num_samples, time, sampling_rate=1.0,
                      temperature=None, failure_point=None, scenario_type='healthy'):
    """
    Generate cooling airflow pressure readings in kilopascals (kPa).

    Healthy range: 103–107 kPa.
    Physical coupling: temperature affects air density, which changes
    the static pressure measured in the enclosure.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        temperature:   temperature array
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of pressure values in kPa
    """
    # Start at 105 kPa nominal
    base = np.full(num_samples, 105.0)

    if temperature is not None:
        base = base - 0.05 * (temperature - 35.0)

    signal = add_noise(base, noise_level=0.01)

    # Pressure drops as cooling fans degrade and fail.
    # A complete fan failure returns the duct to near-ambient pressure
    # (~101.3 kPa), a realistic drop of ≈ 3–4 kPa from the healthy 105 kPa.
    # Rate -0.18 achieves this with the corrected noise std of ~1.05 kPa.
    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=-0.18)

    return signal


# =============================================================================
#  Sensor 7 — Acoustic Noise Level
# =============================================================================

def generate_noise_level(num_samples, time, sampling_rate=1.0,
                         vibration=None, temperature=None,
                         failure_point=None, scenario_type='healthy'):
    """
    Generate acoustic noise readings in decibels (dB).

    Healthy range: 60–65 dB.
    Physical coupling: very strongly correlated with vibration (~+0.99).
    Louder machines vibrate more — fans, drives, and relays all emit sound
    proportional to their mechanical activity. This is why noise and
    vibration track each other so closely.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        vibration:     vibration array (the main driver of acoustic noise)
        temperature:   temperature array (weak secondary effect)
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of noise values in dB
    """
    # Start at 62 dB nominal — a quiet-to-moderate HIL test enclosure
    # (ISO 11690 background level for light industrial: 60–65 dB).
    base = np.full(num_samples, 62.0)

    # Coupling with vibration: ~5 dB per mm/s increase above the 1 mm/s baseline.
    # Physical basis: sound pressure level ∝ vibration velocity; empirically the
    # linear approximation 5 dB/(mm/s) keeps healthy noise at 62 dB and
    # catastrophically failed machinery (≈11 mm/s) at ~112 dB — consistent
    # with heavy industrial grinding/impact noise near failure.
    # This coupling is the primary driver of the ~0.99 correlation with vibration.
    if vibration is not None:
        base = base + 5.0 * (vibration - 1.0)

    # Weak coupling with temperature
    if temperature is not None:
        base = base + 0.1 * (temperature - 37.0)

    signal = add_noise(base, noise_level=0.02)

    # No separate degradation term — the vibration coupling already carries all
    # the failure-time noise escalation.  Adding a degradation term here would
    # double-count the effect and produce physically impossible dB values because
    # add_degradation scales by std(signal), which is already large (~30 dB)
    # due to the vibration coupling being embedded in the signal.

    return signal


# =============================================================================
#  Sensor 8 — Torque
# =============================================================================

def generate_torque(num_samples, time, sampling_rate=1.0,
                    current=None, temperature=None,
                    failure_point=None, scenario_type='healthy'):
    """
    Generate rotational torque readings in Newton-metres (Nm).

    Healthy range: 2.5–3.5 Nm.
    Physical coupling: strongly correlated with current (~+0.87).
    Motor torque is proportional to current (T = k × I), plus a small
    temperature correction from the motor's thermal resistance.

    Args:
        num_samples:   how many data points to create
        time:          numpy array of time values
        sampling_rate: samples per second
        current:       current array (the main driver of torque)
        temperature:   temperature array (small efficiency correction)
        failure_point: sample index where failure occurs
        scenario_type: 'healthy', 'degrading', or 'failing'

    Returns:
        numpy array of torque values in Nm
    """
    # Start at 4 Nm nominal (higher-load machine)
    base = np.full(num_samples, 4.0)

    # Strong coupling with current: T = k × I, so more current → more torque
    if current is not None:
        base = base + 1.5 * (current - 3.5)

    # Small temperature correction on motor efficiency.
    # Hotter windings have higher resistance (copper: +0.39%/°C) and permanent
    # magnets lose field strength, both reducing torque output per amp.
    # The coupling is therefore negative: less torque at higher temperature.
    if temperature is not None:
        base = base - 0.01 * (temperature - 37.0)

    signal = add_noise(base, noise_level=0.03)

    if scenario_type in ('degrading', 'failing') and failure_point is not None:
        signal = add_degradation(signal, failure_point=failure_point,
                                 degradation_rate=0.5)

    return signal
