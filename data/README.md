# Data

## The real data is not included

This project was built on a confidential hospital admissions dataset provided by a **data partner** under a non-disclosure agreement, combined with public weather data. **None of the real data is included in this repository.**

### Why it is excluded

- The original hospital records were patient-level and confidential.
- The aggregated daily counts are still covered by the data partner's confidentiality agreement.
- Publishing any of it — even derived files — would breach that agreement and risk exposing sensitive health information.

Only the **code and methodology** are shared here, plus a small **synthetic sample** so the pipeline can run end-to-end without any real data.

## Expected schema

The pipeline expects a daily table (one row per date) that joins admission counts with weather variables. The columns are:

| Column | Type | Description |
|---|---|---|
| `date` | date | Calendar date (one row per day) |
| `total_admissions` | int | Total patients admitted that day (target) |
| `male_admissions` | int | Admissions, male |
| `female_admissions` | int | Admissions, female |
| `child_admissions` | int | Admissions, child age group |
| `youth_admissions` | int | Admissions, youth age group |
| `adult_admissions` | int | Admissions, adult age group |
| `senior_admissions` | int | Admissions, senior age group |
| `new_admissions` | int | First-time visits |
| `revisit_admissions` | int | Repeat visits |
| `max_temperature` | float | Daily max temperature (°C) |
| `min_temperature` | float | Daily min temperature (°C) |
| `mean_temperature` | float | Daily mean temperature (°C) |
| `max_apparent_temperature` | float | "Feels like" max (°C) |
| `min_apparent_temperature` | float | "Feels like" min (°C) |
| `mean_apparent_temperature` | float | "Feels like" mean (°C) |
| `avg_humidity` | float | Daily mean relative humidity (%) |
| `avg_shortwave_radiation` | float | Daily mean shortwave radiation (W/m²) |
| `sunshine_duration` | float | Sunshine duration (seconds) |
| `daylight_duration` | float | Daylight duration (seconds) |
| `precipitation_sum` | float | Total precipitation (mm) |
| `year` | int | Calendar year (used for filtering) |

`sample_schema.csv` contains these column names plus a few **fully synthetic** placeholder rows. The values are randomly generated and do not represent any real day, place, or patient.

## How to adapt this project to your own data

1. Prepare a daily CSV matching the schema above (a `date` column plus the admission and weather columns).
2. Point the loader at it via `src/config.py` (`DATA_PATH`) or pass the path directly to `load_daily_data()`.
3. Run the walkthrough notebook or the `src/` pipeline.

Don't have data? Run the synthetic generator to create a realistic-looking sample:

```bash
python -m src.generate_synthetic_data --rows 1095 --out data/synthetic_daily.csv
```

The generated file is git-ignored by default so you never commit data by accident.
