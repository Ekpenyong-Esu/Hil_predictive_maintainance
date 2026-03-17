"""
visualizer.py
-------------
Functions for plotting sensor data.

Keeping visualisation separate means:
  - You can generate data without ever importing matplotlib
  - You can swap or extend the plotting code without touching sensor logic
"""

import matplotlib.pyplot as plt


def visualize_sensor_data(df, scenario_id=0, save_path=None):
    """
    Plot all 8 sensors for a chosen scenario, colour-coded by health status.

        green  → healthy
        orange → degrading
        red    → failed

    Args:
        df:          The combined DataFrame from generate_multiple_scenarios()
        scenario_id: Which scenario to plot (default: 0)
        save_path:   File path to save the figure (e.g. 'plot.png').
                     If None, the figure is returned but not saved.

    Returns:
        matplotlib Figure object
    """

    # Filter to the requested scenario only
    scenario_data = df[df['scenario_id'] == scenario_id].copy()

    # Convert sample index to hours for a readable x-axis
    scenario_data['time_hours'] = (scenario_data.index - scenario_data.index[0]) / 3600

    scenario_type = scenario_data['scenario_type'].iloc[0]

    fig, axes = plt.subplots(4, 2, figsize=(15, 12))
    fig.suptitle(
        f'HIL Sensor Data  —  Scenario {scenario_id}  ({scenario_type})',
        fontsize=16, fontweight='bold'
    )

    # Sensor panels configuration
    sensor_panels = [
        ('temperature_C',  'Temperature (°C)',  axes[0, 0]),
        ('voltage_V',      'Voltage (V)',        axes[0, 1]),
        ('current_A',      'Current (A)',        axes[1, 0]),
        ('vibration_mm_s', 'Vibration (mm/s)',   axes[1, 1]),
        ('humidity_pct',   'Humidity (%)',       axes[2, 0]),
        ('pressure_kPa',   'Pressure (kPa)',     axes[2, 1]),
        ('noise_dB',       'Noise (dB)',         axes[3, 0]),
        ('torque_Nm',      'Torque (Nm)',        axes[3, 1]),
    ]

    for column, ylabel, ax in sensor_panels:

        # Scatter each health status in its own colour
        for status, color in [('healthy', 'green'), ('degrading', 'orange'), ('failed', 'red')]:

            mask = scenario_data['health_status'] == status

            if mask.any():
                ax.scatter(
                    scenario_data.loc[mask, 'time_hours'],
                    scenario_data.loc[mask, column],
                    s=3,
                    color=color,
                    alpha=0.7,
                    label=status,
                    linewidths=1,
                )

        # ── Dynamic Y-axis zoom ──────────────────────────────────────────────
        y_min = scenario_data[column].min()
        y_max = scenario_data[column].max()

        margin = (y_max - y_min) * 0.10  # 10% padding

        ax.set_ylim(y_min - margin, y_max + margin)

        # Axis labels and formatting
        ax.set_xlabel('Time (hours)')
        ax.set_ylabel(ylabel)
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")

    return fig