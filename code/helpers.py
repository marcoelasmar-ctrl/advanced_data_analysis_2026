"""Shared code for the Swiss vacancy and interest-rate project.

Anything that more than one notebook needs lives here: file locations, the
feature lists, the year-by-year cross-validation split, the error measures,
the model definitions and a few plotting and output utilities.
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Claude Code was used to build the shared data, modelling, scoring and plotting functions.

# --- Locations -------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"

SEED = 2026

CANTONS = ["ZH", "BE", "LU", "UR", "SZ", "OW", "NW", "GL", "ZG", "FR", "SO", "BS", "BL",
           "SH", "AR", "AI", "SG", "GR", "AG", "TG", "TI", "VD", "VS", "NE", "GE", "JU"]
ROOM_CLASSES = [1, 2, 3, 4, 5, 6]  # 6 stands for "six rooms or more"

# --- Sample design ---------------------------------------------------------

# A forecast is made after the 1 June vacancy census of year t (the "origin")
# and predicts the change in the vacancy rate between t and t + 1.
FIRST_ORIGIN = 2012
LAST_TRAIN_ORIGIN = 2020
LAST_ORIGIN = 2025
VALIDATION_ORIGINS = [2016, 2017, 2018, 2019, 2020]

TARGET = "target"
WEIGHT = "stock"

HOUSING_FEATURES = [
    "vac_rate",        # vacancy rate in the cell, %
    "vac_change",      # change in that rate over the past year, pp
    "rent_share",      # share of vacant flats offered for rent
    "supply_growth",   # growth of the dwelling stock in the past year, %
    "log_stock",       # size of the cell (log number of dwellings)
    "rel_rent",        # log rent relative to the Swiss average for the same flat size
    "ch_vac_rate",     # national vacancy rate for the same flat size, %
    "ch_vac_change",   # its change over the past year, pp
]
RATE_FEATURES = ["saron", "bond10", "mortgage5", "d_saron", "d_bond10", "d_mortgage5"]
CATEGORICAL = ["canton", "rooms"]

FEATURE_SETS = {
    "housing": HOUSING_FEATURES,
    "housing+rates": HOUSING_FEATURES + RATE_FEATURES,
}

MODEL_LABELS = {
    "no_change": "No change",
    "ridge": "Ridge",
    "random_forest": "Random forest",
    "boosting": "Gradient boosting",
    "mlp": "Neural network",
    "gp": "Gaussian process",
}


# --- Data ------------------------------------------------------------------

def load_panel():
    """The cleaned canton x room class x origin table written by 02_clean."""
    return pd.read_csv(PROCESSED / "panel.csv", dtype={"canton": str})


def split_train_test(panel):
    train = panel[panel["origin"] <= LAST_TRAIN_ORIGIN].reset_index(drop=True)
    test = panel[panel["origin"] > LAST_TRAIN_ORIGIN].reset_index(drop=True)
    return train, test


def year_folds(origins, validation_origins=VALIDATION_ORIGINS):
    """Expanding-window folds: fit on every origin before the validation year.

    Training rows from origin k - 1 have targets that are known by the census
    of year k, so nothing from the future leaks into a fold.
    """
    origins = np.asarray(origins)
    return [(np.flatnonzero(origins < year), np.flatnonzero(origins == year))
            for year in validation_origins]


# --- Error measures --------------------------------------------------------

def rmse(y, pred, weight=None):
    return float(np.sqrt(np.average((np.asarray(y) - np.asarray(pred)) ** 2, weights=weight)))


def mae(y, pred, weight=None):
    return float(np.average(np.abs(np.asarray(y) - np.asarray(pred)), weights=weight))


def year_bootstrap(values, years, n_boot=10_000, seed=SEED):
    """Bootstrap the mean of `values`, resampling whole years with replacement.

    Rates are common to every canton in a given year, so rows from the same
    year are not independent. Resampling years keeps that dependence intact.
    Returns the bootstrap draws of the mean.
    """
    by_year = pd.Series(values).groupby(np.asarray(years)).mean().to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(by_year, size=(n_boot, len(by_year)), replace=True)
    return draws.mean(axis=1)


def yearly_t_test(values, years):
    """Diebold-Mariano style test on yearly mean loss differences.

    With one observation per year this is a one-sample t-test with
    (number of years - 1) degrees of freedom. Returns (t statistic, p value).
    """
    by_year = pd.Series(values).groupby(np.asarray(years)).mean()
    t, p = stats.ttest_1samp(by_year, 0.0)
    return float(t), float(p)


# --- Models ----------------------------------------------------------------

def make_pipeline(estimator, numeric):
    """Scale the numeric features, one-hot encode canton and room class, then fit."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def model_specs(seed=SEED):
    """Each model with the (deliberately small) grid searched in cross-validation."""
    return {
        "ridge": (
            Ridge(),
            {"model__alpha": np.logspace(-2, 4, 13)},
        ),
        "random_forest": (
            RandomForestRegressor(n_estimators=300, random_state=seed),
            {"model__max_depth": [4, 8, None],
             "model__min_samples_leaf": [5, 20, 50],
             "model__max_features": [0.33, 1.0]},
        ),
        "boosting": (
            HistGradientBoostingRegressor(random_state=seed),
            {"model__learning_rate": [0.03, 0.1],
             "model__max_depth": [2, 3, 5],
             "model__max_iter": [100, 300],
             "model__min_samples_leaf": [20, 50]},
        ),
        "mlp": (
            MLPRegressor(max_iter=3000, learning_rate_init=1e-3, random_state=seed),
            {"model__hidden_layer_sizes": [(16,), (32, 16)],
             "model__alpha": [0.01, 0.1, 1.0, 10.0]},
        ),
    }


def fit_model(name, numeric, params, data, seed=SEED):
    """Fit one model with given hyperparameters (as chosen in 04_models)."""
    estimator, _ = model_specs(seed)[name]
    pipe = make_pipeline(estimator, numeric)
    pipe.set_params(**params)
    return pipe.fit(data[numeric + CATEGORICAL], data[TARGET])


class SeedAverage:
    """Average the predictions of one model fitted with several random seeds."""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


N_MLP_SEEDS = 5


def fit_final(name, numeric, params, data):
    """The model as used for forecasting.

    A small neural network ends up in a different place for every random
    starting point, so its forecast is the average of five fits. The other
    models are fitted once (the forest and boosting already fix their seed).
    """
    if name == "mlp":
        return SeedAverage([fit_model(name, numeric, params, data, seed=SEED + i)
                            for i in range(N_MLP_SEEDS)])
    return fit_model(name, numeric, params, data)


def load_best_params():
    """Hyperparameters chosen by cross-validation in 04_models."""
    with open(RESULTS / "best_params.json") as f:
        return json.load(f)


# --- Output helpers --------------------------------------------------------

def save_number(key, value):
    """Keep every number quoted in the paper's text in one file, with its source."""
    path = RESULTS / "numbers.json"
    numbers = json.loads(path.read_text()) if path.exists() else {}
    numbers[key] = value
    path.write_text(json.dumps(numbers, indent=2, sort_keys=True) + "\n")


def write_table(df, name, caption, label, **kwargs):
    """Write a DataFrame as a LaTeX table that the paper pulls in with \\input."""
    TABLES.mkdir(parents=True, exist_ok=True)
    latex = df.to_latex(caption=caption, label=f"tab:{label}", position="htbp", **kwargs)
    # A bare % (as in "Vacancy rate (%)") would start a LaTeX comment and swallow the rest of the row.
    latex = re.sub(r"(?<!\\)%", r"\\%", latex)
    # pandas separates the groups of a two-level index with \cline; use booktabs rules instead.
    latex = re.sub(r"\\cline\{[^}]*\}\n(?=\\bottomrule)", "", latex)
    latex = re.sub(r"\\cline\{[^}]*\}", r"\\midrule", latex)
    # Smaller type, narrower column gaps and centring, so the wider tables fit the SIAM text width.
    latex = latex.replace("\\begin{table}[htbp]\n",
                          "\\begin{table}[htbp]\n\\small\n\\centering\n\\setlength{\\tabcolsep}{4pt}\n", 1)
    (TABLES / f"{name}.tex").write_text(latex)


COLORS = {"housing": "#4C72B0", "housing+rates": "#DD8452", "train": "#4C72B0", "test": "#C44E52"}
MODEL_COLORS = {"ridge": "#4C72B0", "random_forest": "#55A868", "boosting": "#8172B3",
                "mlp": "#DD8452", "gp": "#C44E52", "no_change": "0.5"}
MODELS = ["ridge", "random_forest", "boosting", "mlp"]


def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    # No creation date in the PDF, so re-running a notebook does not change an unchanged figure.
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png")
