# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Robustness checks
#
# The two checks fixed in `docs/notes/2026-11-30-pre-registration.md`:
#
# - **Diagnosis ablation:** the baseline in CV without the three diagnosis features
#   coded at discharge.
# - **2023→2024:** the baseline and XGBoost fit on 2023 stays only. This notebook fits
#   them and their recalibrators. The comparison notebook scores them on the 2024 test
#   stays.
#
# Like the model notebooks, this one never touches the test set.

# %%
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score

from analysis import common

RESULTS_DIR = common.RESULTS_DIR

# %% [markdown]
# ## Setup
#
# The same training and recalibration sets as every model.

# %%
train, recal, test = common.load_splits()
print(f"{len(train):,} training stays, {len(recal):,} recalibration stays")

# %% [markdown]
# Both checks reuse the saved final models as templates. `clone` copies a pipeline's
# settings without its fit, so every refit here uses exactly the chosen settings: the
# baseline's `drop="first"` encoder and unpenalized logistic regression, and XGBoost's
# dense encoder and its chosen depth, leaf size, subsample and 1,198 trees.

# %%
BASELINE = clone(joblib.load(RESULTS_DIR / "baseline_logistic" / "model.joblib"))
XGBOOST = clone(joblib.load(RESULTS_DIR / "xgboost" / "model.joblib"))
print(BASELINE)
print(XGBOOST[-1].get_params()["n_estimators"], "trees")

# %% [markdown]
# ## Diagnosis ablation
#
# Diagnosis, MDC and medical/surgical are coded at discharge, so the baseline's CV scores
# may be better than an admission-day model would get
# (`docs/notes/2026-11-07-diagnosis-feature-review.md`). Refitting the baseline without
# them, on the same folds, bounds how much. The real answer lies in between: a doctor
# has a working diagnosis at admission, just not the coded one.

# %%
DIAGNOSIS_FEATURES = [
    "ccsr_diagnosis_code",
    "apr_mdc_code",
    "apr_medical_surgical_description",
]
ABLATION_FEATURES = [f for f in common.FEATURES if f not in DIAGNOSIS_FEATURES]
print(f"{len(ABLATION_FEATURES)} features")


def run_ablation_cv():
    X, y = train[ABLATION_FEATURES], train["y"]
    predictions = pd.DataFrame(index=train.index, columns=["fold", "risk"], dtype=float)
    scores = []
    for fold, (fit_rows, validation_rows) in enumerate(common.FOLDS.split(X, y), start=1):
        model = clone(BASELINE)
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=common.UNKNOWN_LEVELS)
            model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
            risk = model.predict_proba(X.iloc[validation_rows])[:, 1]
        seconds = time.perf_counter() - start
        predictions.iloc[validation_rows] = np.column_stack([np.full(len(risk), fold), risk])
        scores.append(
            common.fold_scores(
                fold,
                y.iloc[validation_rows],
                risk,
                seconds,
                **common.logistic_details(model[-1]),
            )
        )
    return {"scores": pd.DataFrame(scores), "predictions": predictions}


ablation = common.load_or_compute(
    {
        "scores": RESULTS_DIR / "diagnosis_ablation" / "cv_scores.csv",
        "predictions": RESULTS_DIR / "diagnosis_ablation" / "oof_predictions.parquet",
    },
    run_ablation_cv,
)
ablation_scores = ablation["scores"]
common.check_rows(ablation["predictions"], train)
assert ablation_scores["converged"].all(), "A fold didn't converge"

# %% [markdown]
# Are these the baseline's folds? Every stay should be in the same fold in both.

# %%
baseline_oof = pd.read_parquet(RESULTS_DIR / "baseline_logistic" / "oof_predictions.parquet")
assert ablation["predictions"]["fold"].equals(baseline_oof["fold"]), "Folds differ"
print("Same folds as the baseline")

# %% [markdown]
# ### Results
#
# Each fold's score without the diagnosis features, minus the full baseline's on the same
# fold.

# %%
baseline_scores = pd.read_csv(RESULTS_DIR / "baseline_logistic" / "cv_scores.csv")
by_fold = pd.DataFrame(
    {
        "fold": ablation_scores["fold"],
        "auc": ablation_scores["auc"],
        "auc_vs_baseline": ablation_scores["auc"] - baseline_scores["auc"],
        "brier": ablation_scores["brier"],
        "brier_vs_baseline": ablation_scores["brier"] - baseline_scores["brier"],
    }
)
common.show_scores(by_fold)

# %%
common.check_threshold(train)
results = pd.concat(
    [
        common.cv_results("Baseline logistic", baseline_scores),
        common.cv_results("Baseline without diagnosis", ablation_scores),
    ]
)
common.show_scores(results)

# %% [markdown]
# ## 2023 fits
#
# The baseline and XGBoost refit on the 2023 training stays only, with `discharge_year`
# dropped since it's the same for every stay. Platt and isotonic are fit on the 2023
# recalibration stays. The rare-level cutoff stays at 100 training stays, so with half the
# data a few more levels go into "Other".
#
# To refit, delete a folder's `model.joblib`. The predictions and recalibrators take
# seconds, so they rerun every time.

# %%
YEAR_FEATURES = [f for f in common.FEATURES if f != "discharge_year"]
train_2023 = train[train["discharge_year"] == "2023"]
recal_2023 = recal[recal["discharge_year"] == "2023"]
print(f"2023: {len(train_2023):,} training stays, {len(recal_2023):,} recalibration stays")
print(f"Long-stay rate: {train_2023['y'].mean():.2%} train, {recal_2023['y'].mean():.2%} recalibration")


def predict_2023(model, df):
    """Like `common.predict_risk`, but with the features the 2023 models use."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=common.UNKNOWN_LEVELS)
        risk = model.predict_proba(df[YEAR_FEATURES])[:, 1]
    return pd.DataFrame({"risk": risk}, index=df.index)


def fit_2023(template, name):
    def fit():
        model = clone(template)
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=common.UNKNOWN_LEVELS)
            model.fit(train_2023[YEAR_FEATURES], train_2023["y"])
        print(f"{name}: fit in {time.perf_counter() - start:.0f}s")
        return {"model": model}

    out_dir = RESULTS_DIR / name
    model = common.load_or_compute({"model": out_dir / "model.joblib"}, fit)["model"]
    assert list(model.feature_names_in_) == YEAR_FEATURES, "Saved model is out of date"

    recal_predictions = predict_2023(model, recal_2023)
    common.check_rows(recal_predictions, recal_2023)
    recal_predictions.to_parquet(out_dir / "recal_predictions.parquet")
    recalibrators = common.fit_recalibrators(recal_predictions["risk"], recal_2023["y"])
    joblib.dump(recalibrators, out_dir / "recalibrators.joblib")
    return model, recal_predictions


baseline_2023, baseline_2023_recal = fit_2023(BASELINE, "baseline_2023")
assert baseline_2023[-1].n_iter_[0] < baseline_2023[-1].max_iter, "Didn't converge"
xgboost_2023, xgboost_2023_recal = fit_2023(XGBOOST, "xgboost_2023")

# %% [markdown]
# ### Sanity check
#
# How do the 2023 models rank the 2023 recalibration stays, next to the full models on
# the same stays? Neither model trained on these stays, so this shows what halving the
# training data costs before any change between years. It isn't a result: the 2024 score
# comes from the comparison notebook.

# %%
full = {
    "Baseline logistic": joblib.load(RESULTS_DIR / "baseline_logistic" / "model.joblib"),
    "XGBoost": joblib.load(RESULTS_DIR / "xgboost" / "model.joblib"),
}
fit_2023_only = {"Baseline logistic": baseline_2023_recal, "XGBoost": xgboost_2023_recal}
y_recal = recal_2023["y"]
rows = []
for name, model in full.items():
    full_risk = common.predict_risk(model, recal_2023)["risk"]
    risk_2023 = fit_2023_only[name]["risk"]
    rows.append(
        {
            "model": name,
            "auc_full": roc_auc_score(y_recal, full_risk),
            "auc_2023_only": roc_auc_score(y_recal, risk_2023),
            "brier_full": brier_score_loss(y_recal, full_risk),
            "brier_2023_only": brier_score_loss(y_recal, risk_2023),
        }
    )
common.show_scores(pd.DataFrame(rows))
