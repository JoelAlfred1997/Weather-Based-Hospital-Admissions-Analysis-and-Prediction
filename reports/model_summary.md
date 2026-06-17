# Model Summary

A concise, honest summary of the models, settings, and results. Performance figures
are from the original (confidential) dataset; the synthetic sample in this repo will
produce different numbers.

## Task

Regression: predict `total_admissions` (daily count) from weather and calendar
features. Primary focus: skin-related admissions in a high-altitude region.

## Data setup

- One row per day, joining daily admission counts with daily weather variables.
- Modelling focused on the cleaner years (2018, 2019, 2022).
- 80/20 train-test split (`random_state=42`); 5-fold cross-validation for tuning.
- `StandardScaler` used for the scaled models (Linear Regression, SVR).

## Models and results (original dataset)

| Model | MAE | MSE | R² | Notes |
|---|---|---|---|---|
| Linear Regression | — | ~307 | ~0.34 | Interpretable baseline |
| Random Forest | ~13.8 | ~285 | ~0.39 | Best single model |
| Random Forest (5-fold CV) | ~13.7 | ~288 | ~0.32 | CV mean |
| Random Forest (tuned) | ~13.7 | ~282 | **~0.40** | Grid search best |
| SVR (RBF) | — | — | — | Compared; not best |
| Voting ensemble (RF+LR+SVR) | — | — | — | Compared; not best |

Tuned Random Forest hyperparameters: `n_estimators=300`, `max_depth=7`,
`min_samples_split=2`, `min_samples_leaf=1`.

## Key predictors

Feature importance highlighted **temperature, UV / solar radiation, and sunshine
duration** as the strongest predictors of skin-related admissions.

## Honest interpretation

- R² ≈ 0.40 is **modest**: weather explains a meaningful but partial share of daily
  variation. Many other factors (referrals, holidays, outbreaks, staffing, reporting
  gaps) are not captured.
- The metrics used are MAE, MSE, RMSE, and R². Classification metrics (AUC-ROC, F1)
  do **not** apply — this is a regression problem.
- Gradient Boosting and GAMs were considered in the original write-up but **not
  implemented**; only Linear Regression, Random Forest, SVR, and the Voting ensemble
  were actually run.

## Suggested improvements

Time-aware cross-validation (this is time-series data), lag and rolling-window
features, gradient boosting (XGBoost/LightGBM), experiment tracking (e.g. MLflow),
and a small forecasting dashboard.
