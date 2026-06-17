"""Model training and comparison.

Implements the four models from the dissertation:
- Linear Regression (with standardization)
- Random Forest
- Support Vector Regression (SVR)
- Voting ensemble (RF + LR + SVR)

Plus 5-fold cross-validation and grid search for the Random Forest, matching
the original methodology. Note: an 80/20 train-test split is used (as in the
original code), with cross-validation for tuning.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import config
from .evaluation import regression_metrics


def split(X, y):
    """80/20 train-test split with a fixed random state."""
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )


def train_linear_regression(X_train, y_train):
    """Linear Regression in a pipeline with StandardScaler."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, params: dict | None = None):
    """Random Forest regressor (defaults to the tuned best params)."""
    params = params or config.RF_BEST_PARAMS
    model = RandomForestRegressor(random_state=config.RANDOM_STATE, **params)
    model.fit(X_train, y_train)
    return model


def train_svr(X_train, y_train):
    """SVR in a pipeline with StandardScaler (RBF kernel by default)."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR(C=10, epsilon=0.2, kernel="rbf")),
    ])
    model.fit(X_train, y_train)
    return model


def train_voting_ensemble(X_train, y_train):
    """Voting ensemble averaging RandomForest, LinearRegression, and SVR."""
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=7, min_samples_leaf=2,
        min_samples_split=2, random_state=config.RANDOM_STATE,
    )
    lr = LinearRegression()
    svr = SVR(C=10, epsilon=0.2, kernel="rbf")
    model = VotingRegressor(estimators=[("rf", rf), ("lr", lr), ("svr", svr)])
    model.fit(X_train, y_train)
    return model


def cross_validate_rf(X, y, params: dict | None = None) -> dict:
    """5-fold cross-validation for the Random Forest (mean +/- std)."""
    params = params or config.RF_BEST_PARAMS
    model = RandomForestRegressor(random_state=config.RANDOM_STATE, **params)
    kf = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    r2 = cross_val_score(model, X, y, cv=kf, scoring="r2")
    mae = -cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")
    return {
        "R2_mean": float(np.mean(r2)), "R2_std": float(np.std(r2)),
        "MAE_mean": float(np.mean(mae)), "MAE_std": float(np.std(mae)),
    }


def tune_random_forest(X_train, y_train, param_grid: dict | None = None):
    """Grid search the Random Forest. Returns (best_estimator, best_params)."""
    param_grid = param_grid or {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    rf = RandomForestRegressor(random_state=config.RANDOM_STATE)
    search = GridSearchCV(
        rf, param_grid, scoring="neg_mean_squared_error",
        cv=config.CV_FOLDS, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def feature_importance(model, feature_names) -> list[tuple[str, float]]:
    """Return (feature, importance) pairs sorted high-to-low for a tree model."""
    importances = model.feature_importances_
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    return pairs


def evaluate_on_test(model, X_test, y_test) -> dict:
    """Predict on the test set and return regression metrics."""
    return regression_metrics(y_test, model.predict(X_test))
