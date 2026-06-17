"""Central configuration: paths, column groups, and model settings.

No machine-specific absolute paths and no confidential information live here.
Everything is relative to the project root so the project runs anywhere.
"""

from pathlib import Path

# ---- Paths (relative to project root) ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Default input file. Override by passing a path to load_daily_data(),
# or point this at your own daily CSV (see data/README.md for the schema).
DATA_PATH = DATA_DIR / "synthetic_daily.csv"

# ---- Target ----
TARGET = "total_admissions"

# ---- Column groups ----
# Admission breakdown columns (dropped from the feature matrix so the model
# only learns from weather/time, not from other admission counts).
ADMISSION_COLUMNS = [
    "total_admissions", "male_admissions", "female_admissions",
    "child_admissions", "youth_admissions", "adult_admissions",
    "senior_admissions", "new_admissions", "revisit_admissions",
]

# Raw weather variables expected in the input data.
WEATHER_COLUMNS = [
    "max_temperature", "min_temperature", "mean_temperature",
    "max_apparent_temperature", "min_apparent_temperature", "mean_apparent_temperature",
    "avg_humidity", "avg_shortwave_radiation",
    "sunshine_duration", "daylight_duration", "precipitation_sum",
]

# Features used by the simple Linear Regression baseline (matches the
# original dissertation's explicit feature list, including engineered terms).
LINEAR_FEATURES = [
    "DTR", "avg_humidity", "avg_shortwave_radiation", "heat_index",
    "temp_humidity_interaction", "sunshine_duration", "daylight_duration",
    "max_temperature", "min_temperature", "mean_temperature",
    "max_apparent_temperature", "min_apparent_temperature", "mean_apparent_temperature",
]

# Years the dissertation focused on (cleaner years). Set to None to use all.
MODEL_YEARS = [2018, 2019, 2022]

# ---- Modelling settings ----
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80/20 train-test split (as in the original code)
CV_FOLDS = 5             # 5-fold cross-validation for tuning

# Best Random Forest hyperparameters found by grid search in the original work.
RF_BEST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 7,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
}
