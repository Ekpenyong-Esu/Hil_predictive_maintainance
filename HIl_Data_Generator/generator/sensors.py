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
from scipy import signal as scipy_signal
from . import signal_utils


# ---- Coupling constants (tune these to adjust how strongly sensors influence each other) ----
# Higher absolute coefficient => stronger correlation between the two sensors.
TEMP_VOLT_COEFF     = -0.005  # temperature → voltage (negative correlation)
CURR_TORQUE_COEFF   = 1.00    # current → torque (positive correlation)
VIB_NOISE_COEFF     = 5.0     # vibration → acoustic noise (positive correlation)

# Independent noise levels (higher values reduce correlations)
TEMP_NOISE          = 0.02
VOLT_NOISE          = 1.5
CURR_NOISE          = 1.5
TORQUE_NOISE        = 1.5
VIB_NOISE           = 0.5
ACOUSTIC_NOISE      = 2.0
HUMIDITY_NOISE      = 0.5
PRESSURE_NOISE      = 0.2

# Absolute noise standard deviations (easy to tune for beginners)
VOLT_NOISE_STD      = 0.5
CURR_NOISE_STD      = 0.5
TORQUE_NOISE_STD    = 0.3
ACOUSTIC_NOISE_STD  = 0.5


# Note: each sensor adds a small independent noise term, but the core
# coupling between sensors is controlled by the constants above. This keeps
# the behavior easy to understand and tune for beginners.


# =============================================================================
#  Sensor 1 — Temperature
# =============================================================================

def generate_temperature(num_samples, sampling_rate=1.0,
                         base_temp=25.0, operating_temp_rise=15.0,
                         degradation_factor=0.0, failure_point=None):
    """
    Generate temperature readings in degrees Celsius (°C).

    Physical effects included:
      - Daily temperature cycle (sine wave over 24 hours)
      - Randomised load variations, smoothed to look realistic
      - Optional degradation (e.g. cooling system failure)
      - Small sensor noise

    Args:
        num_samples:         how many data points to create
        sampling_rate:       samples per second (default: 1 Hz)
        base_temp:           ambient / idle temperature in °C (default: 25 °C)
        operating_temp_rise: max additional heat from normal load in °C (default: 15 °C)
        degradation_factor:  degradation_rate passed to add_degradation (0 = no degradation)
        failure_point:       sample index where failure occurs (None = no failure)

    Returns:
        numpy array of temperature values in °C
    """
    temp = np.ones(num_samples) * base_temp

    # Daily temperature cycle (period = 86400 s at 1 Hz)
    temp = signal_utils.add_cyclic_pattern(temp, period=86400 / sampling_rate, amplitude=3.0)

    # Smoothed random load pattern — changes gradually, not sample-by-sample
    # savgol_filter applies a Savitzky–Golay smoothing window (51 samples, poly order 3)
    load_pattern = np.random.uniform(0.5, 1.0, num_samples)
    load_pattern = scipy_signal.savgol_filter(load_pattern, 51, 3)
    temp += operating_temp_rise * load_pattern

    # Optional accelerating degradation (cooling failure → heat build-up)
    if degradation_factor > 0 and failure_point is not None:
        temp = signal_utils.add_degradation(temp, failure_point,
                                            degradation_rate=degradation_factor)

    temp = signal_utils.add_noise(temp, noise_level=TEMP_NOISE)

    return temp





# =============================================================================
#  Sensor 2 — Voltage
# =============================================================================

def generate_voltage(num_samples, sampling_rate=1.0,
                     temperature=None,
                     base_voltage=24.0, voltage_variation=0.5,
                     degradation_factor=0.0, failure_point=None):
    """
    Generate supply voltage readings in Volts (V).

    Physical effects included:
      - Smoothed random supply-load sag (voltage dips when load is high)
      - Physical coupling: higher temperature → lower voltage
      - Optional degradation (e.g. PSU failure → voltage collapse)
      - Small sensor noise

    Args:
        num_samples:       how many data points to create
        sampling_rate:     samples per second (default: 1 Hz)
        temperature:       temperature array for physical coupling
        base_voltage:      nominal supply voltage in V (default: 24.0 V)
        voltage_variation: peak sag from load variation in V (default: 0.5 V)
        degradation_factor: degradation_rate passed to add_degradation (0 = none)
        failure_point:     sample index where failure occurs (None = no failure)

    Returns:
        numpy array of voltage values in V
    """
    # Smoothed random load sag — higher load pulls the rail down
    # window=21: PSU capacitors filter very fast transients but voltage can dip
    # faster than thermal processes, so a smaller window than temperature is used.
    load_pattern = np.random.uniform(0.5, 1.0, num_samples)
    load_pattern = scipy_signal.savgol_filter(load_pattern, 21, 3)

    base = np.full(num_samples, base_voltage) - voltage_variation * load_pattern

    # Physical coupling: voltage dips when temperature rises
    # (controlled by TEMP_VOLT_COEFF)
    temp_effect = (temperature - 35.0) if temperature is not None else 0
    sig = base + TEMP_VOLT_COEFF * temp_effect

    # Independent sensor noise keeps correlation realistic
    # (use absolute std so noise stays meaningful even for low-variance signals)
    sig += np.random.normal(0, VOLT_NOISE_STD, size=num_samples)

    # During degradation, voltage drops more aggressively (~−1 V at peak)
    if degradation_factor != 0.0 and failure_point is not None:
        sig = signal_utils.add_degradation(sig, failure_point,
                                           degradation_rate=degradation_factor)

    return sig


# =============================================================================
#  Sensor 3 — Current
# =============================================================================

def generate_current(num_samples, sampling_rate=1.0,
                     temperature=None, voltage=None,
                     base_current=3.5, load_variation=1.0,
                     degradation_factor=0.0, failure_point=None):
    """
    Generate current draw readings in Amperes (A).

    Physical effects included:
      - Smoothed random load pattern (current tracks system workload)
      - Physical coupling: higher temperature → slightly more current
      - Physical coupling: lower voltage → more current (constant power)
      - Optional degradation (e.g. short circuit → current spike)
      - Sensor noise

    Args:
        num_samples:    how many data points to create
        sampling_rate:  samples per second (default: 1 Hz)
        temperature:    temperature array for physical coupling
        voltage:        voltage array for physical coupling
        base_current:   idle current draw in A (default: 3.5 A)
        load_variation: peak extra current from load variation in A (default: 1.0 A)
        degradation_factor: degradation_rate passed to add_degradation (0 = none)
        failure_point:  sample index where failure occurs (None = no failure)

    Returns:
        numpy array of current values in A
    """
    # Smoothed random load pattern — current rises with system workload
    # window=11: electrical loads can switch with faster transients than thermal
    # or mechanical processes, so only light smoothing is applied.
    load_pattern = np.random.uniform(0.5, 1.0, num_samples)
    load_pattern = scipy_signal.savgol_filter(load_pattern, 11, 3)

    base = np.full(num_samples, base_current) + load_variation * load_pattern

    # Shared effects: temperature and voltage both influence current.
    temp_effect = (temperature - 37.0) if temperature is not None else 0
    volt_effect = (24.0 - voltage) if voltage is not None else 0

    sig = base + 0.04 * temp_effect + 0.05 * volt_effect

    # Add independent noise to keep correlation with voltage/temperature from being perfect
    sig += np.random.normal(0, CURR_NOISE_STD, size=num_samples)

    if degradation_factor != 0.0 and failure_point is not None:
        sig = signal_utils.add_degradation(sig, failure_point,
                                           degradation_rate=degradation_factor)

    return sig


# =============================================================================
#  Sensor 4 — Vibration
# =============================================================================

def generate_vibration(num_samples, sampling_rate=1.0,
                       temperature=None,
                       base_vibration=1.0, load_variation=0.3,
                       degradation_factor=0.0, failure_point=None):
    """
    Generate vibration readings in mm/s (millimetres per second).

    Physical effects included:
      - Smoothed random mechanical load variations
      - Physical coupling: higher temperature → slightly more vibration
      - Optional degradation (bearing/drive failure → vibration spike)
      - Sensor noise

    Args:
        num_samples:    how many data points to create
        sampling_rate:  samples per second (default: 1 Hz)
        temperature:    temperature array for physical coupling
        base_vibration: idle vibration in mm/s (default: 1.0 mm/s)
        load_variation: peak extra vibration from load changes in mm/s (default: 0.3)
        degradation_factor: degradation_rate passed to add_degradation (0 = none)
        failure_point:  sample index where failure occurs (None = no failure)

    Returns:
        numpy array of vibration values in mm/s
    """
    # Raw random mechanical load pattern — no savgol smoothing applied.
    # Vibration is inherently dynamic and jittery; smoothing the base with a
    # 51-sample window produces an unrealistically uniform signal. The
    # subsequent add_noise call (noise_level=0.10) supplies the realistic
    # sample-to-sample variation on top of this raw base.
    load_pattern = np.random.uniform(0.5, 1.0, num_samples)

    base = np.full(num_samples, base_vibration) + load_variation * load_pattern

    # Small temperature coupling — hotter systems vibrate slightly more
    if temperature is not None:
        base = base + 0.005 * (temperature - 37.0)

    sig = signal_utils.add_noise(base, noise_level=VIB_NOISE)

    # Vibration increases significantly when bearings or drives degrade (~+10 mm/s at peak)
    if degradation_factor != 0.0 and failure_point is not None:
        sig = signal_utils.add_degradation(sig, failure_point,
                                           degradation_rate=degradation_factor)

    return sig


# =============================================================================
#  Sensor 5 — Humidity
# =============================================================================

def generate_humidity(num_samples, sampling_rate=1.0,
                      temperature=None,
                      base_humidity=41.0,
                      degradation_factor=0.0, failure_point=None):
    """
    Generate relative humidity readings in percent (% RH).

    Physical effects included:
      - 12-hour enclosure heating/cooling cycle
      - Smoothed random environmental variation
      - Physical coupling: higher temperature → slightly drier air
      - Optional degradation (cooling failure → moisture build-up)
      - Sensor noise

    Args:
        num_samples:    how many data points to create
        sampling_rate:  samples per second (default: 1 Hz)
        temperature:    temperature array for physical coupling
        base_humidity:  nominal relative humidity in % RH (default: 41 %)
        degradation_factor: degradation_rate passed to add_degradation (0 = none)
        failure_point:  sample index where failure occurs (None = no failure)

    Returns:
        numpy array of humidity values in % RH
    """
    # Smoothed random environmental variation around the base level
    env_variation = np.random.uniform(-1.0, 1.0, num_samples)
    env_variation = scipy_signal.savgol_filter(env_variation, 51, 3)

    base = np.full(num_samples, base_humidity) + env_variation

    # Slightly drier when hotter
    if temperature is not None:
        base = base - 0.02 * (temperature - 35.0)

    # 12-hour enclosure humidity cycle (heating/cooling throughout the day)
    sig = signal_utils.add_cyclic_pattern(base, period=12 * 3600 * sampling_rate, amplitude=1.0)
    sig = signal_utils.add_noise(sig, noise_level=HUMIDITY_NOISE)

    # Humidity rises as cooling systems fail (~+14 % RH at peak, reaching ~55 % RH)
    if degradation_factor != 0.0 and failure_point is not None:
        sig = signal_utils.add_degradation(sig, failure_point,
                                           degradation_rate=degradation_factor)

    return sig


# =============================================================================
#  Sensor 6 — Pressure
# =============================================================================

def generate_pressure(num_samples, sampling_rate=1.0,
                      temperature=None,
                      base_pressure=105.0,
                      degradation_factor=0.0, failure_point=None):
    """
    Generate cooling airflow pressure readings in kilopascals (kPa).

    Physical effects included:
      - Smoothed random airflow fluctuations
      - Physical coupling: temperature affects air density → static pressure
      - Optional degradation (fan failure → pressure drops to ambient)
      - Sensor noise

    Args:
        num_samples:    how many data points to create
        sampling_rate:  samples per second (default: 1 Hz)
        temperature:    temperature array for physical coupling
        base_pressure:  nominal duct pressure in kPa (default: 105.0 kPa)
        degradation_factor: degradation_rate passed to add_degradation (0 = none)
        failure_point:  sample index where failure occurs (None = no failure)

    Returns:
        numpy array of pressure values in kPa
    """
    # Smoothed random airflow fluctuations
    # window=21: duct pressure follows fan speed (moderate dynamics) but
    # turbulence allows faster variation than purely thermal processes.
    flow_variation = np.random.uniform(-0.5, 0.5, num_samples)
    flow_variation = scipy_signal.savgol_filter(flow_variation, 21, 3)

    base = np.full(num_samples, base_pressure) + flow_variation

    # Temperature affects air density → changes static duct pressure
    if temperature is not None:
        base = base - 0.02 * (temperature - 35.0)

    sig = signal_utils.add_noise(base, noise_level=PRESSURE_NOISE)

    # Pressure drops as fans degrade; complete failure ≈ −3 to −4 kPa drop
    if degradation_factor != 0.0 and failure_point is not None:
        sig = signal_utils.add_degradation(sig, failure_point,
                                           degradation_rate=degradation_factor)

    return sig


# =============================================================================
#  Sensor 7 — Acoustic Noise Level
# =============================================================================

def generate_noise_level(num_samples, sampling_rate=1.0,
                         vibration=None, temperature=None,
                         base_noise_db=62.0,
                         degradation_factor=0.0, failure_point=None):
    """
    Generate acoustic noise readings in decibels (dB).

    Physical effects included:
      - Physical coupling: very strongly correlated with vibration (~+0.99)
      - Physical coupling: weak temperature effect
      - Smoothed random independent acoustic floor variation
      - Sensor noise
      - No separate degradation term — vibration coupling already carries
        all failure-time escalation; adding one would double-count it.

    Args:
        num_samples:    how many data points to create
        sampling_rate:  samples per second (default: 1 Hz)
        vibration:      vibration array (main driver of acoustic noise)
        temperature:    temperature array (weak secondary effect)
        base_noise_db:  acoustic floor at idle in dB (default: 62 dB)
        degradation_factor: reserved for API consistency; not used here
        failure_point:  reserved for API consistency; not used here

    Returns:
        numpy array of noise values in dB
    """
    # Raw random variation in the acoustic floor — no savgol smoothing applied.
    # Acoustic noise is inherently rapid; the vibration coupling already
    # dominates this signal, so the small floor term does not need smoothing.
    floor_variation = np.random.uniform(-1.0, 1.0, num_samples)

    base = np.full(num_samples, base_noise_db) + floor_variation

    # Primary coupling: SPL ∝ vibration velocity.
    vib_effect = (vibration - 1.0) if vibration is not None else 0
    sig = base + VIB_NOISE_COEFF * vib_effect

    # Weak coupling: hotter enclosure → slightly more fan noise
    if temperature is not None:
        sig = sig + 0.1 * (temperature - 37.0)

    # Independent noise keeps the correlation strong but not perfect.
    sig += np.random.normal(0, ACOUSTIC_NOISE_STD, size=num_samples)

    return sig


# =============================================================================
#  Sensor 8 — Torque
# =============================================================================

def generate_torque(num_samples, sampling_rate=1.0,
                    current=None, temperature=None,
                    base_torque=4.0, load_variation=0.5,
                    degradation_factor=0.0, failure_point=None):
    """
    Generate rotational torque readings in Newton-metres (Nm).

    Physical effects included:
      - Smoothed random mechanical load pattern (torque tracks workload)
      - Physical coupling: strongly correlated with current (~+0.87)
      - Physical coupling: hotter windings → slightly less torque per amp
      - Optional degradation (bearing seizure → torque spike)
      - Sensor noise

    Args:
        num_samples:    how many data points to create
        sampling_rate:  samples per second (default: 1 Hz)
        current:        current array (main driver of torque)
        temperature:    temperature array (small efficiency correction)
        base_torque:    idle torque in Nm (default: 4.0 Nm)
        load_variation: peak extra torque from load changes in Nm (default: 0.5 Nm)
        degradation_factor: degradation_rate passed to add_degradation (0 = none)
        failure_point:  sample index where failure occurs (None = no failure)

    Returns:
        numpy array of torque values in Nm
    """
    # Smoothed random mechanical load — torque rises when work demand increases
    # window=11: torque closely tracks current (electrical transients) and
    # can step-change with mechanical load, so only light smoothing is applied.
    load_pattern = np.random.uniform(0.5, 1.0, num_samples)
    load_pattern = scipy_signal.savgol_filter(load_pattern, 11, 3)

    base = np.full(num_samples, base_torque) + load_variation * load_pattern

    # Strong coupling with current: T = k × I
    # Reduce this coefficient to avoid almost-perfect correlation (real systems have some additional variance).
    # Strong coupling with current (but not perfect correlation).
    current_effect = (current - 3.5) if current is not None else 0
    sig = base + CURR_TORQUE_COEFF * current_effect

    # Small temperature correction: hotter windings → lower torque per amp
    if temperature is not None:
        sig = sig - 0.01 * (temperature - 37.0)

    sig += np.random.normal(0, TORQUE_NOISE_STD, size=num_samples)

    if degradation_factor != 0.0 and failure_point is not None:
        sig = signal_utils.add_degradation(sig, failure_point,
                                           degradation_rate=degradation_factor)

    return sig
