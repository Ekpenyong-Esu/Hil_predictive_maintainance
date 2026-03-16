# generator/__init__.py
# ---------------------
# This file turns the 'generator' folder into a Python package.
# It exposes the most commonly used functions at the package level,
# so users can simply write:
#
#     from generator import generate_multiple_scenarios, visualize_sensor_data

from .dataset import generate_complete_dataset, generate_multiple_scenarios
from .visualizer import visualize_sensor_data
