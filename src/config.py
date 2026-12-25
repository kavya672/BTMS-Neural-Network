
"""
Central configuration for the Battery Thermal AI project.

All important project settings, safety thresholds,
dataset parameters and file locations are maintained here.
"""

from pathlib import Path

# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

REAL_DATA_DIR = DATA_DIR / "real"

MODEL_DIR = PROJECT_ROOT / "saved_models"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

PLOT_DIR = OUTPUT_DIR / "plots"

METRICS_DIR = OUTPUT_DIR / "metrics"

REPORT_DIR = OUTPUT_DIR / "reports"


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

RANDOM_SEED = 42


# --------------------------------------------------
# SYNTHETIC DATASET CONFIGURATION
# --------------------------------------------------

NUM_SAMPLES = 3000

INPUT_COLUMNS = [
    "reynolds",
    "inlet_temp_c",
    "np_conc_pct"
]

OUTPUT_COLUMNS = [
    "max_temp_c",
    "delta_t_c",
    "pressure_drop_pa"
]

ALL_COLUMNS = INPUT_COLUMNS + OUTPUT_COLUMNS


# Training ranges for the three input parameters

INPUT_RANGES = {
    "reynolds": (400.0, 700.0),
    "inlet_temp_c": (15.0, 35.0),
    "np_conc_pct": (0.0, 4.0)
}


# --------------------------------------------------
# NEURAL NETWORK CONFIGURATION
# --------------------------------------------------

INPUT_SIZE = 3

HIDDEN_SIZES = [32, 32]

OUTPUT_SIZE = 3

ACTIVATION = "relu"


# --------------------------------------------------
# SAFETY THRESHOLDS
# --------------------------------------------------

SAFE_MIN_TEMP = 15.0
SAFE_MAX_TEMP = 45.0

WARNING_MAX_TEMP = 50.0

SAFE_MAX_DELTA_T = 5.0

WARNING_MAX_DELTA_T = 7.0

# Exactly 45°C and exactly 5°C are WARNING.
# Exactly 50°C and exactly 7°C are WARNING.
# Values above those upper limits are CRITICAL.


# --------------------------------------------------
# UNCERTAINTY CONFIGURATION
# --------------------------------------------------

MC_DROPOUT_PASSES = 50

# These are initial illustrative uncertainty limits.
# They will need calibration against real validation data.

MAX_TEMP_UNCERTAINTY_LIMIT = 2.0
DELTA_T_UNCERTAINTY_LIMIT = 0.75
PRESSURE_UNCERTAINTY_LIMIT = 200.0


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

LOG_LEVEL = "INFO"
LOG_FILE = PROJECT_ROOT / "battery_thermal_ai.log"
