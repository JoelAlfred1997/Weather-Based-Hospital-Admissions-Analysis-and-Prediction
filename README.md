# Weather-Based Hospital Admissions Analysis and Prediction

This started as my MSc Data Science dissertation. I looked at whether daily weather can help explain and predict how many patients a hospital admits each day, with a focus on skin-related cases in a high-altitude region. I've since rebuilt the original notebook into something cleaner and reproducible, which is what's in this repo.

## A note on the data

The hospital admissions data came from a data partner under a confidentiality agreement, so I can't share any of it here, not even the cleaned or aggregated versions. The weather data came from Open-Meteo, which is public.

To keep the repo useful without exposing anything, the code runs on a small synthetic sample with the same column layout as the real data. So you can clone this, run the whole pipeline, and see how it works, just with made-up numbers. Details are in [`data/README.md`](data/README.md).

## What the project does

The basic idea: hospitals need to plan staffing and resources, and weather seems to nudge admissions up and down. Heat, UV, humidity and sunshine all affect health, and skin conditions in particular. If weather carries a useful signal, even a rough one, that's worth something for planning, especially in remote areas where capacity is tight.

So I joined several years of daily admission counts with daily weather variables and tried to predict the daily total.

## How it works

The pipeline goes through the usual stages:

1. Load the daily data (admissions joined to weather by date).
2. Clean it. Real hospital data is gappy, so I quantify the missingness, drop years that are too sparse, fill the remaining gaps with time interpolation, and make sure the demographic breakdowns don't exceed the daily total. I kept genuine spikes like the 2020 COVID period rather than treating them as errors.
3. Engineer a few features: daily temperature range, a heat index, a temperature-humidity interaction, plus some calendar features.
4. Explore the data with distributions, seasonal patterns, and correlation heatmaps.
5. Train and compare four models: Linear Regression, Random Forest, SVR, and a voting ensemble of the three. I used an 80/20 train-test split, StandardScaler for the scaled models, 5-fold cross-validation, and a grid search for the Random Forest.
6. Score everything with MAE, MSE, RMSE, and R². It's a regression problem, so those are the metrics that apply.

## Repository layout

```
weather-hospital-admissions-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── 01_project_walkthrough_sanitised.ipynb
├── src/
│   ├── config.py
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── modelling.py
│   ├── evaluation.py
│   ├── visualisation.py
│   └── generate_synthetic_data.py
├── reports/
│   └── model_summary.md
├── data/
│   ├── README.md
│   └── sample_schema.csv
└── outputs/
```

## Running it

```bash
# install dependencies
pip install -r requirements.txt

# generate a synthetic sample (the real data isn't included)
python -m src.generate_synthetic_data --rows 1095 --out data/synthetic_daily.csv

# open the walkthrough
jupyter notebook notebooks/01_project_walkthrough_sanitised.ipynb
```

## Using your own data

If you have a daily CSV that matches the schema in [`data/README.md`](data/README.md), point `DATA_PATH` in `src/config.py` at it (or pass the path straight to `load_daily_data`). Nothing else changes.

## Results

These numbers are from the original confidential dataset. I'm documenting them for honesty, but the synthetic sample will give you different figures because its signal is made up.

Random Forest came out best, with an R² of about 0.40 after tuning and an average error of roughly 13 to 14 admissions a day. The strongest predictors for skin admissions were temperature, UV radiation, and sunshine duration. General admissions correlated with a wider mix of weather variables, including humidity.

I'll be upfront that 0.40 isn't a high R². Weather clearly carries signal, but it's only one of many things driving admissions, and the model can't see the rest (referrals, holidays, outbreaks, reporting gaps). There's more detail in [`reports/model_summary.md`](reports/model_summary.md).

## What I'd do differently now

The original was a single long notebook with hardcoded paths, which is partly why I rebuilt it. If I kept going I'd switch to time-aware cross-validation since this is time-series data, add lag and rolling-window features, try gradient boosting, and track experiments properly instead of reading numbers off notebook cells. A small forecast dashboard would be a nice end goal.

## What it covers

Cleaning and imputing messy real-world time-series data, merging two very different sources, EDA, feature engineering, model comparison, tuning, and reasonably careful evaluation. And handling confidential data responsibly, which mattered a lot here.

## License

[MIT](LICENSE)
