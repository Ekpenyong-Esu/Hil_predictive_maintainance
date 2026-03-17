"""
signal_utils.py
---------------
Low-level helper functions for manipulating signals.

These are the building blocks used by every sensor generator.
Think of them as a toolbox — each tool does one small, well-defined job:

    add_noise           → makes a signal a little jagged (real sensors are never perfect)
    add_drift           → slowly shifts a signal over time (sensors age)
    add_cyclic_pattern  → adds a repeating wave (e.g. temperature rising every day)
    add_degradation     → adds an accelerating worsening as failure approaches

None of these functions know anything about sensors — they only work on
raw numpy arrays, which makes them easy to test and reuse.
"""

import numpy as np


def add_noise(signal_data, noise_level=0.01):
    """
    Add random Gaussian noise to a signal.

    Args:
        signal_data: numpy array of values
        noise_level: noise strength relative to the signal's standard deviation
                     (0.01 = 1% noise, 0.1 = 10% noise).
                     Using the standard deviation ensures that nearly-flat signals
                     (e.g. a stable voltage rail or pressure line) still receive
                     realistic measurement noise proportional to their variability.

    Returns:
        numpy array with noise added
    """
    noise = np.random.normal(0, noise_level * np.std(signal_data), len(signal_data))
    return signal_data + noise


def add_drift(signal_data, drift_rate=0.0001):
    """
    Add a slow linear drift to simulate sensor aging or calibration errors.

    Example: a temperature sensor that reads 0.1 °C higher every 1000 samples.

    Args:
        signal_data: numpy array of values
        drift_rate:  how much the signal drifts per sample

    Returns:
        numpy array with drift added
    """
    drift = drift_rate * np.arange(len(signal_data))
    return signal_data + drift


def add_cyclic_pattern(base_signal, period=1000, amplitude=1.0):
    """
    Add a repeating (sine-wave) pattern to a signal.

    Use this for things like daily temperature cycles or load cycles.

    Args:
        base_signal: numpy array of values
        period:      how many samples make one full cycle (e.g. 86400 for 1 day at 1 Hz)
        amplitude:   how tall the wave is (in the same units as the signal)

    Returns:
        numpy array with the cyclic pattern added
    """
    cycle = amplitude * np.sin(2 * np.pi * np.arange(len(base_signal)) / period)
    return base_signal + cycle


def add_degradation(signal_data, failure_point=None, degradation_rate=0.001):
    """
    Add progressive degradation that accelerates as it approaches a failure point.

    How it works:
      - Degradation is zero until 70% of the way to the failure point.
      - After that it grows exponentially — getting worse faster and faster.
      - After the failure point it stays at the peak degradation value.

    Args:
        signal_data:      numpy array of values
        failure_point:    sample index where failure occurs (None = no failure)
        degradation_rate: controls how strong the degradation effect is

    Returns:
        numpy array with degradation added
    """
    num_samples = len(signal_data)
    if failure_point is None:
        failure_point = num_samples

    degradation = np.zeros(num_samples)
    degradation_start = int(failure_point * 0.7)  # degradation starts from 70% of the dataset to failure point

    for i in range(degradation_start, min(failure_point, num_samples)):
        progress = (i - degradation_start) / (failure_point - degradation_start)  # progress from 0 to 1 as we approach failure

        # Exponential curve: slow at first, then rapid near the failure point.
        # Scale by std so the degradation amplitude is proportional to the
        # signal's natural variability. After fixing add_noise to use mean-based
        # reference, every signal now has a non-zero std, so this is safe.
        degradation[i] = degradation_rate * np.exp(3 * progress) * np.std(signal_data)

    # After failure, keep degradation at its peak value
    if failure_point < num_samples:
        degradation[failure_point:] = degradation[failure_point - 1]  # keep degradation at the maximum level after failure

    return signal_data + degradation
