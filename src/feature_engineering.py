"""Feature engineering.

Recreates the engineered features from the dissertation:
- DTR: daily temperature range (max - min)
- heat_index: a simple combined temperature + humidity measure
- temp_humidity_interaction: mean_temperature * avg_humidity
plus calendar features useful for the tree models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Returns a new DataFrame."""
    df = df.copy()

    # Daily temperature range
    if {"max_temperature", "min_temperature"}.issubset(df.columns):
        df["DTR"] = df["max_temperature"] - df["min_temperature"]

    # Temperature-humidity interaction
    if {"mean_temperature", "avg_humidity"}.issubset(df.columns):
        df["temp_humidity_interaction"] = df["mean_temperature"] * df["avg_humidity"]

    # Simple heat index (a transparent approximation, not the full NWS formula)
    if {"mean_temperature", "avg_humidity"}.issubset(df.columns):
        t = df["mean_temperature"]
        rh = df["avg_humidity"]
        df["heat_index"] = t + 0.05 * rh * (t / 30.0)

    # Calendar features
    if "date" in df.columns:
        df["month"] = df["date"].dt.month
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_year"] = df["date"].dt.dayofyear

    return df


def build_linear_feature_matrix(df: pd.DataFrame):
    """Return (X, y) for the Linear Regression baseline using the explicit list."""
    features = [c for c in config.LINEAR_FEATURES if c in df.columns]
    X = df[features]
    y = df[config.TARGET]
    return X, y


def build_tree_feature_matrix(df: pd.DataFrame):
    """Return (X, y) for tree/ensemble models.

    Drops the date and all admission-count columns so the model learns only
    from weather and time features, then one-hot encodes any categoricals.
    """
    drop_cols = set(config.ADMISSION_COLUMNS) | {"date", "year"}
    # 'weather_code' may exist in real data; drop if present.
    drop_cols |= {"weather_code"}
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    X = pd.get_dummies(X, drop_first=True)
    y = df[config.TARGET]
    return X, y
