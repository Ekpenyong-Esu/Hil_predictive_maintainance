"""
dataset.py
----------
This module builds complete, labelled sensor datasets by calling the sensor
functions in sensors.py in the correct dependency order.

Two public functions:

    generate_complete_dataset(...)
        → generates ONE scenario (one machine run) as a DataFrame

    generate_multiple_scenarios(...)
        → generates MANY scenarios and stacks them into one big DataFrame
          with 'scenario_id' and 'scenario_type' columns added

Typical usage (from the notebook):

    from generator import generate_multiple_scenarios
    df = generate_multiple_scenarios(num_healthy=5, num_degrading=5, num_failing=5)
    df.to_csv('hil_synthetic_sensor_data.csv', index=False)
"""

import numpy as np
import pandas as pd

from .sensors import (
    generate_temperature,
    generate_voltage,
    generate_current,
    generate_vibration,
    generate_humidity,
    generate_pressure,
    generate_noise_level,
    generate_torque,
)
from .visualizer import visualize_sensor_data  # noqa: F401  (re-exported for convenience)


# =============================================================================
#  Single-scenario generator
# =============================================================================

def generate_complete_dataset(num_samples=5000, sampling_rate=1.0,
                               scenario_type='healthy', failure_point=None):
    """
    Generate one complete, labelled sensor dataset for a single scenario.

    Sensors are generated in order of physical dependency so that the
    physical couplings produce realistic correlations:

        1. temperature  (no dependencies)
        2. voltage      (depends on temperature)
        3. current      (depends on temperature and voltage)
        4. vibration    (depends on temperature)
        5. humidity     (depends on temperature)
        6. pressure     (depends on temperature)
        7. noise        (depends on vibration and temperature)
        8. torque       (depends on current and temperature)

    Args:
        num_samples:   how many time steps to generate (default: 5,000)
        sampling_rate: samples per second (default: 1 Hz = 1 sample/second)
        scenario_type: 'healthy', 'degrading', or 'failing'
        failure_point: which sample index failure occurs at.
                       If None, it is calculated automatically from scenario_type.

    Returns:
        pandas DataFrame with 13 columns:
            timestamp, temperature_C, voltage_V, current_A,
            vibration_mm_s, humidity_pct, pressure_kPa,
            noise_dB, torque_Nm,
            health_status, time_to_failure, scenario_type
            (scenario_id is added later by generate_multiple_scenarios)
    """

    # ── Step 1: Work out when (if ever) failure occurs ─────────────────────────
    if scenario_type == 'healthy':
        failure_point = None  # healthy scenarios never fail

    elif failure_point is None:
        if scenario_type == 'degrading':
            # Failure near the end — long, slow degradation phase
            failure_point = int(num_samples * 0.90)
        elif scenario_type == 'failing':
            # Failure earlier — more aggressive, shorter degradation phase
            failure_point = int(num_samples * 0.80)

    # ── Step 3: Generate sensors in dependency order ───────────────────────────
    _is_deg = scenario_type in ('degrading', 'failing')

    # Helper: return a failure_point staggered by offset_ratio.
    # Positive offset → sensor degrades/fails later than temperature.
    # Negative offset → sensor degrades/fails earlier (e.g. bearing wear).
    def _fp(offset_ratio):
        if failure_point is None:
            return None
        return max(1, min(num_samples - 1, int(failure_point * (1.0 + offset_ratio))))

    temperature = generate_temperature(
        num_samples, sampling_rate,
        degradation_factor=0.42 if _is_deg else 0.0,
        failure_point=failure_point)         # baseline — all other staggers relative to this

    voltage = generate_voltage(
        num_samples, sampling_rate,
        temperature=temperature,
        degradation_factor=-0.17 if _is_deg else 0.0,
        failure_point=_fp(+0.05))            # PSU compensates a little longer (+5 %)

    current = generate_current(
        num_samples, sampling_rate,
        temperature=temperature, voltage=voltage,
        degradation_factor=0.05 if _is_deg else 0.0,
        failure_point=_fp(+0.05))            # current draw follows thermal, slightly delayed

    vibration = generate_vibration(
        num_samples, sampling_rate,
        temperature=temperature,
        degradation_factor=5.0 if _is_deg else 0.0,
        failure_point=_fp(-0.20))            # bearing wear is the earliest symptom (−20 %)

    humidity = generate_humidity(
        num_samples, sampling_rate,
        temperature=temperature,
        degradation_factor=0.04 if _is_deg else 0.0,
        failure_point=_fp(+0.15))            # moisture builds up after thermal peak (+15 %)

    pressure = generate_pressure(
        num_samples, sampling_rate,
        temperature=temperature,
        degradation_factor=-0.02 if _is_deg else 0.0,
        failure_point=_fp(-0.05))            # fan slows slightly before full thermal failure (−5 %)

    noise = generate_noise_level(
        num_samples, sampling_rate,
        vibration=vibration, temperature=temperature)  # driven by vibration — no separate degradation

    torque = generate_torque(
        num_samples, sampling_rate,
        current=current, temperature=temperature,
        degradation_factor=0.0,              # torque tracks current via CURR_TORQUE_COEFF — no independent degradation
        failure_point=None)

    # ── Step 4: Build the health labels ────────────────────────────────────────
    # Every row starts as 'healthy' with no failure coming (time_to_failure = -1)
    health_status   = np.full(num_samples, 'healthy', dtype=object)
    time_to_failure = np.full(num_samples, -1.0)

    if failure_point is not None:
        degradation_start = int(failure_point * 0.7)

        # Label the degrading phase (from 70% of the way to failure onward)
        health_status[degradation_start:failure_point] = 'degrading'

        # Label the failed phase (everything after the failure point)
        health_status[failure_point:] = 'failed'

        # Vectorised countdown: each row holds how many samples until failure
        idxs = np.arange(num_samples)
        time_to_failure[degradation_start:failure_point] = (
            failure_point - idxs[degradation_start:failure_point]
        )
        time_to_failure[failure_point:] = 0

    # ── Step 5: Build timestamps starting from 2026-06-01 00:00:00 ────────────
    timestamps = pd.date_range(
        start='2026-06-01 00:00:00',
        periods=num_samples,
        freq=pd.tseries.frequencies.to_offset(pd.Timedelta(seconds=1 / sampling_rate)),
    )

    # ── Step 6: Assemble the DataFrame ────────────────────────────────────────
    df = pd.DataFrame({
        'timestamp':       timestamps,
        'temperature_C':   temperature,
        'voltage_V':       voltage,
        'current_A':       current,
        'vibration_mm_s':  vibration,
        'humidity_pct':    humidity,
        'pressure_kPa':    pressure,
        'noise_dB':        noise,
        'torque_Nm':       torque,
        'health_status':   health_status,
        'time_to_failure': time_to_failure,
        'scenario_type':   scenario_type,
    })

    return df


# =============================================================================
#  Multi-scenario generator
# =============================================================================

def generate_multiple_scenarios(num_healthy=5, num_degrading=5, num_failing=5,
                                 num_samples=5000, sampling_rate=1.0):
    """
    Generate multiple scenarios and stack them into one big DataFrame.

    Each scenario gets a unique integer 'scenario_id' (0, 1, 2, ...) so
    you can later split the data by scenario for training and testing —
    this prevents data leakage between the splits.

    Default produces 15 scenarios = 75,000 rows total:
        5 healthy   × 5,000 rows each
        5 degrading × 5,000 rows each
        5 failing   × 5,000 rows each

    Args:
        num_healthy:   number of healthy scenarios to generate (default: 5)
        num_degrading: number of degrading scenarios to generate (default: 5)
        num_failing:   number of failing scenarios to generate (default: 5)
        num_samples:   rows per scenario (default: 5,000)
        sampling_rate: samples per second (default: 1 Hz)

    Returns:
        pandas DataFrame with all scenarios stacked vertically.
        Includes 'scenario_id' (int) and 'scenario_type' (str) columns.
    """
    all_scenarios = []
    scenario_id   = 0  # starts at 0, increments after each scenario

    print("Generating healthy scenarios...")
    for i in range(num_healthy):
        df = generate_complete_dataset(num_samples, sampling_rate,
                                       scenario_type='healthy')
        df['scenario_id'] = scenario_id
        all_scenarios.append(df)
        scenario_id += 1
        print(f"  Healthy scenario {i + 1}/{num_healthy} done (id={scenario_id - 1})")

    print("Generating degrading scenarios...")
    for i in range(num_degrading):
        df = generate_complete_dataset(num_samples, sampling_rate,
                                       scenario_type='degrading')
        df['scenario_id'] = scenario_id
        all_scenarios.append(df)
        scenario_id += 1
        print(f"  Degrading scenario {i + 1}/{num_degrading} done (id={scenario_id - 1})")

    print("Generating failing scenarios...")
    for i in range(num_failing):
        df = generate_complete_dataset(num_samples, sampling_rate,
                                       scenario_type='failing')
        df['scenario_id'] = scenario_id
        all_scenarios.append(df)
        scenario_id += 1
        print(f"  Failing scenario {i + 1}/{num_failing} done (id={scenario_id - 1})")

    # Stack all scenarios into one DataFrame and reset the integer index
    combined = pd.concat(all_scenarios, ignore_index=True)

    # Print a quick summary so the user can verify the output
    print(f"\n{'='*55}")
    print(f"Dataset generated: {len(combined):,} rows × {len(combined.columns)} columns")
    print(f"Scenarios: {num_healthy} healthy | {num_degrading} degrading | {num_failing} failing")
    print("\nHealth status breakdown:")
    print(combined['health_status'].value_counts().to_string())
    print(f"{'='*55}")

    return combined
