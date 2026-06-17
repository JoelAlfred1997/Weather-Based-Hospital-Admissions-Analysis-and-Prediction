"""Generate a synthetic daily dataset matching the project schema.

This lets anyone run the full pipeline without the confidential real data.
The data is entirely random (with a mild, fake weather->admissions signal so
the models have something to learn). It does NOT represent any real day,
place, patient, or organisation.

Usage:
    python -m src.generate_synthetic_data --rows 1095 --out data/synthetic_daily.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(rows: int = 1095, seed: int = 42, start: str = "2018-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=rows, freq="D")
    doy = dates.dayofyear.to_numpy()

    # Seasonal temperature signal (warmer mid-year)
    seasonal = np.sin((doy / 365.0) * 2 * np.pi - np.pi / 2)
    mean_temp = 18 + 8 * seasonal + rng.normal(0, 2.5, rows)
    dtr = rng.uniform(6, 14, rows)
    max_temp = mean_temp + dtr / 2
    min_temp = mean_temp - dtr / 2
    humidity = np.clip(65 - 15 * seasonal + rng.normal(0, 8, rows), 20, 98)
    radiation = np.clip(190 + 90 * seasonal + rng.normal(0, 30, rows), 10, 350)
    sunshine = np.clip(30000 + 8000 * seasonal + rng.normal(0, 4000, rows), 0, 46000)
    daylight = np.clip(40000 + 5000 * seasonal + rng.normal(0, 1000, rows), 30000, 50000)
    precip = rng.choice([0, 0, 0, 0, 1, 3, 8, 20], rows) * rng.uniform(0.5, 1.5, rows)

    # A modest, fake signal: admissions rise with heat, UV/radiation, sunshine
    base = 30
    signal = (
        0.6 * (mean_temp - 18)
        + 0.03 * (radiation - 190)
        + 0.0003 * (sunshine - 30000)
    )
    total = np.clip(base + signal + rng.normal(0, 8, rows), 1, None).round().astype(int)

    male = (total * rng.uniform(0.35, 0.5, rows)).round().astype(int)
    female = total - male
    child = (total * rng.uniform(0.05, 0.2, rows)).round().astype(int)
    youth = (total * rng.uniform(0.05, 0.2, rows)).round().astype(int)
    senior = (total * rng.uniform(0.05, 0.2, rows)).round().astype(int)
    adult = np.clip(total - child - youth - senior, 0, None)
    new = (total * rng.uniform(0.3, 0.7, rows)).round().astype(int)
    revisit = np.clip(total - new, 0, None)

    return pd.DataFrame({
        "date": dates,
        "total_admissions": total,
        "male_admissions": male,
        "female_admissions": female,
        "child_admissions": child,
        "youth_admissions": youth,
        "adult_admissions": adult,
        "senior_admissions": senior,
        "new_admissions": new,
        "revisit_admissions": revisit,
        "max_temperature": max_temp.round(1),
        "min_temperature": min_temp.round(1),
        "mean_temperature": mean_temp.round(1),
        "max_apparent_temperature": (max_temp + rng.uniform(0, 2, rows)).round(1),
        "min_apparent_temperature": (min_temp - rng.uniform(0, 2, rows)).round(1),
        "mean_apparent_temperature": mean_temp.round(1),
        "avg_humidity": humidity.round(1),
        "avg_shortwave_radiation": radiation.round(1),
        "sunshine_duration": sunshine.round(0),
        "daylight_duration": daylight.round(0),
        "precipitation_sum": precip.round(1),
        "year": dates.year,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic daily data.")
    parser.add_argument("--rows", type=int, default=1095, help="number of days")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/synthetic_daily.csv")
    args = parser.parse_args()

    df = generate(rows=args.rows, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} synthetic rows to {out}")


if __name__ == "__main__":
    main()
