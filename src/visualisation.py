"""Plotting helpers used in EDA and model evaluation.

All functions return a matplotlib Figure so the caller decides whether to show
or save it. Nothing here touches confidential data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_admissions_over_time(df, target="total_admissions"):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["date"], df[target], color="steelblue", linewidth=0.8)
    ax.set_title("Daily Admissions Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Admissions")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df, columns=None):
    cols = columns or df.select_dtypes("number").columns.tolist()
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=7)
    ax.set_title("Correlation Heatmap")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(y_true, y_pred, title="Actual vs Predicted"):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(np.asarray(y_true), color="blue", label="Actual")
    ax.plot(np.asarray(y_pred), color="red", alpha=0.7, label="Predicted")
    ax.set_title(title)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Admissions")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_feature_importance(pairs, top_n=20, title="Top Feature Importances"):
    pairs = pairs[:top_n]
    names = [p[0] for p in pairs][::-1]
    vals = [p[1] for p in pairs][::-1]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(names, vals, color="skyblue")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig
