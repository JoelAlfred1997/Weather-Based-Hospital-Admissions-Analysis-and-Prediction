"""Load the daily admissions + weather dataset.

The real data is confidential and not shipped. This loader works with any CSV
matching the schema in data/README.md. If no file is found, it points you to
the synthetic generator so the pipeline can still run.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from . import config


def load_daily_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the daily dataset and parse the date column.

    Parameters
    ----------
    path : optional
        Path to a daily CSV. Defaults to ``config.DATA_PATH``.

    Returns
    -------
    pandas.DataFrame
        One row per day, with a parsed ``date`` column and a ``year`` column.
    """
    path = Path(path) if path is not None else config.DATA_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"No data file at '{path}'.\n"
            "The real dataset is confidential and not included in this repo.\n"
            "Generate a synthetic sample instead:\n"
            "    python -m src.generate_synthetic_data --rows 1095 "
            "--out data/synthetic_daily.csv\n"
            "See data/README.md for the expected schema."
        )

    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        if "year" not in df.columns:
            df["year"] = df["date"].dt.year
    return df
