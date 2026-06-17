"""Cleaning and preprocessing.

Mirrors the dissertation methodology: handle missing days with time-based
interpolation, optionally drop sparse days/years, and filter to the years
used for modelling. No confidential logic — purely generic data cleaning.
"""

from __future__ import annotations

import pandas as pd

from . import config


def report_missing(df: pd.DataFrame) -> pd.Series:
    """Return the count of missing values per column."""
    return df.isna().sum().sort_values(ascending=False)


def drop_sparse_years(df: pd.DataFrame, min_days: int = 200) -> pd.DataFrame:
    """Drop calendar years with fewer than ``min_days`` rows.

    In the original data the first and last years were only partially
    recorded, so they were excluded to avoid biasing the analysis.
    """
    counts = df.groupby("year").size()
    keep = counts[counts >= min_days].index
    return df[df["year"].isin(keep)].copy()


def time_interpolate(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Fill missing values using time-based interpolation.

    Requires a ``date`` column. Estimates a missing day's value from the
    surrounding days, which suits gappy time-series data.
    """
    df = df.sort_values("date").copy()
    cols = columns or df.select_dtypes("number").columns.tolist()
    df = df.set_index("date")
    df[cols] = df[cols].interpolate(method="time", limit_direction="both")
    return df.reset_index()


def enforce_count_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Keep demographic sub-counts from exceeding the daily total.

    Equivalent to the original use of ``clip`` to maintain integrity between
    total admissions and its breakdowns.
    """
    df = df.copy()
    for col in config.ADMISSION_COLUMNS:
        if col != config.TARGET and col in df.columns:
            df[col] = df[col].clip(lower=0, upper=df[config.TARGET])
    return df


def filter_model_years(df: pd.DataFrame, years: list[int] | None = None) -> pd.DataFrame:
    """Filter to the years used for modelling (default: config.MODEL_YEARS)."""
    years = years if years is not None else config.MODEL_YEARS
    if years is None:
        return df.copy()
    return df[df["year"].isin(years)].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning sequence used before feature engineering."""
    df = drop_sparse_years(df)
    df = time_interpolate(df)
    df = enforce_count_consistency(df)
    return df
