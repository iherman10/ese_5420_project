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
# # Model comparison
#
# The only notebook that uses the test set, and it's run once. Everything it reports was
# fixed in advance in `docs/notes/2026-11-30-pre-registration.md` and its addendum
# `docs/notes/2026-11-30-pre-registration-addendum.md`; figures follow
# `docs/notes/2026-11-12-recalibration-and-comparison.md`.
#
# It loads each model's final fit and recalibrators, predicts the 100,000 test stays
# raw, with Platt and with isotonic, and reports:
#
# - AUC, Brier, precision and recall with paired bootstrap intervals
# - the recommended model, by the pre-registered rule
# - calibration out-of-fold and on the test set
# - the fairness statistics by payer and race, and the two pre-registered contrasts
# - the 2023→2024 check

# %%
import warnings

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from analysis import common

RESULTS_DIR = common.RESULTS_DIR
OUT_DIR = RESULTS_DIR / "comparison"
OUT_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## Setup
#
# The four models, in order from simplest to most complex. The order is used by the
# recommended-model rule. `VERSIONS` are the three versions of each model's risk;
# `HEADLINE` is the pre-registered one for precision, recall and fairness.

# %%
MODELS = {
    "Baseline logistic": "baseline_logistic",
    "Lasso logistic": "penalized_logistic",
    "Decision tree": "decision_tree",
    "XGBoost": "xgboost",
}
VERSIONS = ["raw", "platt", "isotonic"]
HEADLINE = "platt"
N_BOOT = 1000
LEVEL = 0.95

train, recal, test = common.load_splits()
y_train, y_test = train["y"], test["y"].to_numpy()
common.check_threshold(train)
print(f"{len(test):,} test stays, {y_test.mean():.2%} long")

# %% [markdown]
# Each saved model is checked against the recalibration-set predictions saved by its
# notebook, so a stale or mismatched file stops the run before the test set is scored.

# %%
models, recalibrators = {}, {}
for name, folder in MODELS.items():
    model = joblib.load(RESULTS_DIR / folder / "model.joblib")
    saved = pd.read_parquet(RESULTS_DIR / folder / "recal_predictions.parquet")
    common.check_rows(saved, recal)
    assert np.allclose(saved["risk"], common.predict_risk(model, recal)["risk"]), name
    models[name] = model
    recalibrators[name] = joblib.load(RESULTS_DIR / folder / "recalibrators.joblib")
print("All four models match their saved recalibration-set predictions")

# %% [markdown]
# ## Out-of-fold calibration
#
# Training data only: each model's out-of-fold risks, before any recalibration. 10 bins
# at the deciles of predicted risk (fewer if risks tie, as for the tree).

# %%
def calibration_points(y, risk, bins=10):
    observed, predicted = calibration_curve(y, risk, n_bins=bins, strategy="quantile")
    return predicted, observed


def diagonal(ax):
    """Diagonal and square axes, sized to every point plotted so far, so none is cut."""
    top = max(max(line.get_xdata().max(), line.get_ydata().max()) for line in ax.lines)
    limit = np.ceil(top * 1.05 * 20) / 20
    ax.plot([0, limit], [0, limit], color="gray", linestyle="--", linewidth=1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Average predicted risk")
    ax.set_ylabel("Share who stayed more than 7 days")


fig, ax = plt.subplots(figsize=(6, 5))
for name, folder in MODELS.items():
    oof = pd.read_parquet(RESULTS_DIR / folder / "oof_predictions.parquet")
    common.check_rows(oof, train)
    ax.plot(*calibration_points(y_train, oof["risk"]), marker="o", label=name)
diagonal(ax)
ax.set_title("Out-of-fold calibration, training set")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "calibration_oof.png", dpi=150)

# %% [markdown]
# ## Test predictions
#
# This is where the test set is first used. Each model predicts every test stay, and
# both recalibrators are applied to those raw risks.

# %%
def score_test():
    columns = {}
    for name, model in models.items():
        raw = common.predict_risk(model, test)["risk"]
        calibrated = common.recalibrate(recalibrators[name], raw)
        columns[(name, "raw")] = raw.to_numpy()
        columns[(name, "platt")] = calibrated["platt"]
        columns[(name, "isotonic")] = calibrated["isotonic"]
    predictions = pd.DataFrame(columns, index=test.index)
    predictions.columns = [f"{m}|{v}" for m, v in predictions.columns]
    return {"predictions": predictions}


test_predictions = common.load_or_compute(
    {"predictions": OUT_DIR / "test_predictions.parquet"}, score_test
)["predictions"]
assert test_predictions.index.equals(test.index), "Saved results are out of date"
assert test_predictions.notna().all().all()
risks = {
    tuple(column.split("|")): test_predictions[column].to_numpy()
    for column in test_predictions.columns
}

# %% [markdown]
# ## Paired bootstrap
#
# Each replicate resamples the 100,000 test stays with replacement and scores every
# model and version on that same resample, so differences between models are paired.
# Each replicate has its own seed from one `SeedSequence`, so the result doesn't depend
# on how the work is split across processes.
#
# Group results resample within each group: payer groups for payer, race groups for race.
# A contrast between two groups is computed from the same replicate. AUC and Brier by
# group use the headline (Platt) risks only; the calibration gap is computed for every
# version.

# %%
GROUPS = {
    (column, group): test[column].isin(levels).to_numpy()
    for column, groups in common.GROUPS.items()
    for group, levels in groups.items()
}
for (column, group), mask in GROUPS.items():
    print(f"{column} / {group}: {mask.sum():,} test stays, {y_test[mask].mean():.2%} long")

CONTRASTS = {
    "Medicaid − Commercial": (("payment_typology_1", "Medicaid"), ("payment_typology_1", "Commercial")),
    "Black − White": (("race", "Black/African American"), ("race", "White")),
}


def scores_on(y, risk_by_key, index):
    """Overall AUC and Brier of every model and version on the stays in `index`."""
    yb = y[index]
    out = {}
    for (model, version), risk in risk_by_key.items():
        out[f"{model}|{version}|auc"] = roc_auc_score(yb, risk[index])
        out[f"{model}|{version}|brier"] = brier_score_loss(yb, risk[index])
    return out


def group_scores_on(y, risk_by_key, index_by_group):
    """Per group: calibration gap for every model and version, AUC and Brier for the
    headline version."""
    out = {}
    for (column, group), index in index_by_group.items():
        yb = y[index]
        for (model, version), risk in risk_by_key.items():
            out[f"{model}|{version}|{group}|gap"] = yb.mean() - risk[index].mean()
            if version == HEADLINE:
                out[f"{model}|{version}|{group}|auc"] = roc_auc_score(yb, risk[index])
                out[f"{model}|{version}|{group}|brier"] = brier_score_loss(yb, risk[index])
    return out


def one_replicate(seed, y, risk_by_key, group_rows):
    rng = np.random.default_rng(seed)
    overall = rng.integers(0, len(y), len(y))
    by_group = {key: rng.choice(rows, size=len(rows)) for key, rows in group_rows.items()}
    return {**scores_on(y, risk_by_key, overall), **group_scores_on(y, risk_by_key, by_group)}


def run_bootstrap():
    seeds = np.random.SeedSequence(common.SEED).spawn(N_BOOT)
    group_rows = {key: np.flatnonzero(mask) for key, mask in GROUPS.items()}
    replicates = Parallel(n_jobs=-1)(
        delayed(one_replicate)(seed, y_test, risks, group_rows) for seed in seeds
    )
    return {"replicates": pd.DataFrame(replicates)}


boot = common.load_or_compute(
    {"replicates": OUT_DIR / "bootstrap.parquet"}, run_bootstrap
)["replicates"]
assert len(boot) == N_BOOT


def interval(values):
    """Percentile interval at `LEVEL`."""
    tail = (1 - LEVEL) / 2 * 100
    return np.percentile(values, [tail, 100 - tail])


# %% [markdown]
# Point estimates come from the full test set; intervals from the bootstrap.

# %%
point = scores_on(y_test, risks, np.arange(len(y_test)))
point_groups = group_scores_on(
    y_test, risks, {key: np.flatnonzero(mask) for key, mask in GROUPS.items()}
)
# A saved bootstrap must have exactly the statistics the current code computes. If a
# scoring function changes, delete `bootstrap.parquet` so it's recomputed.
assert set(boot.columns) == set(point) | set(point_groups), "bootstrap.parquet is out of date"

# %% [markdown]
# ## Overall results
#
# AUC and Brier for every model and version, each with its interval, and its difference
# from the baseline's same version with that difference's interval. A difference whose
# interval includes zero is a tie. Precision and recall flag stays at or above
# `common.THRESHOLD` and are shown without intervals, for awareness only.

# %%
rows = []
for model in MODELS:
    for version in VERSIONS:
        row = {"model": model, "version": version}
        for metric in ["auc", "brier"]:
            key = f"{model}|{version}|{metric}"
            base = f"Baseline logistic|{version}|{metric}"
            low, high = interval(boot[key])
            diff_low, diff_high = interval(boot[key] - boot[base])
            row |= {
                metric: point[key],
                f"{metric}_low": low,
                f"{metric}_high": high,
                f"{metric}_vs_baseline": point[key] - point[base],
                f"{metric}_vs_baseline_low": diff_low,
                f"{metric}_vs_baseline_high": diff_high,
                f"{metric}_vs_baseline_tie": diff_low <= 0 <= diff_high,
            }
        flagged = risks[(model, version)] >= common.THRESHOLD
        row["precision"] = precision_score(y_test, flagged, zero_division=np.nan)
        row["recall"] = recall_score(y_test, flagged)
        rows.append(row)
overall = pd.DataFrame(rows)
overall.to_csv(OUT_DIR / "test_scores.csv", index=False)
common.show_scores(overall[overall["version"] == HEADLINE].drop(columns="version"))

# %% [markdown]
# Platt keeps the order of stays, so its AUC equals the raw AUC. Isotonic creates ties,
# which can move AUC slightly. How much?

# %%
for model in MODELS:
    raw, iso = point[f"{model}|raw|auc"], point[f"{model}|isotonic|auc"]
    platt = point[f"{model}|platt|auc"]
    assert np.isclose(raw, platt), f"{model}: Platt changed AUC"
    print(f"{model}: isotonic − raw AUC = {iso - raw:+.5f}")

# %% [markdown]
# ## Recommended model
#
# The pre-registered rule: take the model with the best test AUC. If its bootstrap AUC
# difference from a simpler model includes zero, recommend the simplest such model
# instead. Simpler means earlier in `MODELS`. AUC is the same raw and Platt, so the
# headline version is used.

# %%
auc = {model: point[f"{model}|{HEADLINE}|auc"] for model in MODELS}
best = max(auc, key=auc.get)
recommended = best
for model in MODELS:
    if model == best:
        break
    low, high = interval(boot[f"{best}|{HEADLINE}|auc"] - boot[f"{model}|{HEADLINE}|auc"])
    print(f"{best} − {model}: AUC {auc[best] - auc[model]:+.5f} ({low:+.5f}, {high:+.5f})")
    if low <= 0 <= high:
        recommended = model
        break
print(f"Best test AUC: {best}. Recommended: {recommended}")

# %% [markdown]
# Every model's test AUC minus the recommended model's, with its paired interval, for the
# paper's appendix.

# %%
rows = []
for model in MODELS:
    diff = boot[f"{model}|{HEADLINE}|auc"] - boot[f"{recommended}|{HEADLINE}|auc"]
    low, high = interval(diff)
    rows.append(
        {
            "model": model,
            "auc_vs_recommended": auc[model] - auc[recommended],
            "auc_vs_recommended_low": low,
            "auc_vs_recommended_high": high,
        }
    )
auc_vs_recommended = pd.DataFrame(rows)
auc_vs_recommended.to_csv(OUT_DIR / "auc_vs_recommended.csv", index=False)
auc_vs_recommended

# %% [markdown]
# ## Test-set ROC
#
# Raw risks; Platt gives the same curves.

# %%
fig, ax = plt.subplots(figsize=(5.5, 5))
for model in MODELS:
    fpr, tpr, _ = roc_curve(y_test, risks[(model, "raw")])
    ax.plot(fpr, tpr, label=f"{model} ({auc[model]:.3f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC, test set")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "roc_test.png", dpi=150)

# %% [markdown]
# ## Test-set calibration
#
# One panel per model, each with its raw, Platt and isotonic risks on the same stays.

# %%
fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 4.2), sharey=True)
for ax, model in zip(axes, MODELS):
    for version in VERSIONS:
        ax.plot(*calibration_points(y_test, risks[(model, version)]), marker="o", label=version)
    diagonal(ax)
    ax.set_title(model)
for ax in axes[1:]:
    ax.set_ylabel("")
axes[0].legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "calibration_test.png", dpi=150)

# %% [markdown]
# ## Fairness
#
# For each group, the calibration gap: observed long-stay rate minus mean predicted risk.
# A positive gap means the model underpredicts that group. Reported for every model and
# version, with intervals from the within-group bootstrap; headline is Platt.
#
# The gaps and the two contrasts below are pre-registered. AUC and Brier by group are
# exploratory, so they're labeled that way in the table.

# %%
rows = []
for model in MODELS:
    for version in VERSIONS:
        for (column, group), mask in GROUPS.items():
            key = f"{model}|{version}|{group}"
            low, high = interval(boot[f"{key}|gap"])
            row = {
                "model": model,
                "version": version,
                "feature": column,
                "group": group,
                "stays": int(mask.sum()),
                "observed": y_test[mask].mean(),
                "predicted": risks[(model, version)][mask].mean(),
                "gap": point_groups[f"{key}|gap"],
                "gap_low": low,
                "gap_high": high,
            }
            if version == HEADLINE:
                for metric in ["auc", "brier"]:
                    m_low, m_high = interval(boot[f"{key}|{metric}"])
                    row |= {
                        f"exploratory_{metric}": point_groups[f"{key}|{metric}"],
                        f"exploratory_{metric}_low": m_low,
                        f"exploratory_{metric}_high": m_high,
                    }
            rows.append(row)
by_group = pd.DataFrame(rows)
by_group.to_csv(OUT_DIR / "fairness_by_group.csv", index=False)
common.show_scores(
    by_group[(by_group["model"] == recommended) & (by_group["version"] == HEADLINE)]
    .drop(columns=["model", "version"])
)

# %% [markdown]
# ### Pre-registered contrasts
#
# The Medicaid gap minus the commercial gap, and the Black/African American gap minus the
# White gap. These two are the confirmatory fairness results; any other comparison is
# exploratory.

# %%
rows = []
for model in MODELS:
    for version in VERSIONS:
        for contrast, ((_, a), (_, b)) in CONTRASTS.items():
            first, second = f"{model}|{version}|{a}|gap", f"{model}|{version}|{b}|gap"
            low, high = interval(boot[first] - boot[second])
            rows.append(
                {
                    "model": model,
                    "version": version,
                    "contrast": contrast,
                    "difference": point_groups[first] - point_groups[second],
                    "low": low,
                    "high": high,
                    "includes_zero": low <= 0 <= high,
                }
            )
contrasts = pd.DataFrame(rows)
contrasts.to_csv(OUT_DIR / "fairness_contrasts.csv", index=False)
common.show_scores(contrasts[contrasts["version"] == HEADLINE].drop(columns="version"))

# %% [markdown]
# ### Calibration by group
#
# The recommended model's headline risks. 10 bins at the deciles of predicted risk within
# each group.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
for ax, (column, title) in zip(axes, [("payment_typology_1", "Payer"), ("race", "Race")]):
    for (feature, group), mask in GROUPS.items():
        if feature == column:
            risk = risks[(recommended, HEADLINE)][mask]
            ax.plot(*calibration_points(y_test[mask], risk), marker="o", label=group)
    diagonal(ax)
    ax.set_title(f"{title}: {recommended}, {HEADLINE}")
    ax.legend()
axes[1].set_ylabel("")
fig.tight_layout()
fig.savefig(OUT_DIR / "calibration_by_group.png", dpi=150)

# %% [markdown]
# ## 2023→2024
#
# The baseline and XGBoost fit on 2023 stays only (`analysis/robustness_checks.py`),
# scored on the 2024 test stays. Two comparisons, each with a bootstrap that resamples
# within each year of the test set (`docs/notes/2026-11-30-pre-registration-addendum.md`):
#
# - **Same model, next year (headline):** the 2023-only model on the 2024 test stays minus
#   on the 2023 test stays (`vs_2023`). Not paired, since the stays differ.
# - **Same stays, different training data:** the 2023-only model minus the full model, on
#   the 2024 test stays (`vs_full`). Paired, but it mixes the year change with having half
#   the training data.
#
# For each: AUC, Brier and the calibration gap (observed minus mean predicted), raw and
# headline. The full models' numbers are the same predictions as above.

# %%
YEAR_MODELS = {"Baseline logistic": "baseline_2023", "XGBoost": "xgboost_2023"}
is_2024 = (test["discharge_year"] == "2024").to_numpy()
year_rows = {"2023": np.flatnonzero(~is_2024), "2024": np.flatnonzero(is_2024)}
print({year: len(rows) for year, rows in year_rows.items()})

year_risks = {}
recal_2023 = recal[recal["discharge_year"] == "2023"]


def predict_year_model(model, df):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=common.UNKNOWN_LEVELS)
        return model.predict_proba(df[list(model.feature_names_in_)])[:, 1]


for name, folder in YEAR_MODELS.items():
    model = joblib.load(RESULTS_DIR / folder / "model.joblib")
    assert "discharge_year" not in model.feature_names_in_
    saved = pd.read_parquet(RESULTS_DIR / folder / "recal_predictions.parquet")
    common.check_rows(saved, recal_2023)
    assert np.allclose(saved["risk"], predict_year_model(model, recal_2023)), name
    raw = predict_year_model(model, test)
    calibrated = common.recalibrate(joblib.load(RESULTS_DIR / folder / "recalibrators.joblib"), raw)
    year_risks[(name, "2023 only", "raw")] = raw
    year_risks[(name, "2023 only", HEADLINE)] = calibrated[HEADLINE]
    year_risks[(name, "full", "raw")] = risks[(name, "raw")]
    year_risks[(name, "full", HEADLINE)] = risks[(name, HEADLINE)]


def year_scores(y, risk_by_key, index_by_year):
    out = {}
    for (model, fit, version), risk in risk_by_key.items():
        for year, index in index_by_year.items():
            yb, rb = y[index], risk[index]
            prefix = f"{model}|{fit}|{version}|{year}"
            out[f"{prefix}|auc"] = roc_auc_score(yb, rb)
            out[f"{prefix}|brier"] = brier_score_loss(yb, rb)
            out[f"{prefix}|gap"] = yb.mean() - rb.mean()
    return out


def one_year_replicate(seed, y, risk_by_key, rows_by_year):
    rng = np.random.default_rng(seed)
    resampled = {year: rng.choice(rows, size=len(rows)) for year, rows in rows_by_year.items()}
    return year_scores(y, risk_by_key, resampled)


def run_year_bootstrap():
    seeds = np.random.SeedSequence([common.SEED, 2024]).spawn(N_BOOT)
    replicates = Parallel(n_jobs=-1)(delayed(one_year_replicate)(seed, y_test, year_risks, year_rows) for seed in seeds)
    return {"replicates": pd.DataFrame(replicates)}


year_boot = common.load_or_compute(
    {"replicates": OUT_DIR / "bootstrap_2023_2024.parquet"}, run_year_bootstrap
)["replicates"]
year_point = year_scores(y_test, year_risks, year_rows)
assert len(year_boot) == N_BOOT and set(year_boot.columns) == set(year_point), (
    "bootstrap_2023_2024.parquet is out of date"
)

rows = []
for model in YEAR_MODELS:
    for version in ["raw", HEADLINE]:
        for metric in ["auc", "brier", "gap"]:
            only_24 = f"{model}|2023 only|{version}|2024|{metric}"
            only_23 = f"{model}|2023 only|{version}|2023|{metric}"
            full_24 = f"{model}|full|{version}|2024|{metric}"
            vs_full = interval(year_boot[only_24] - year_boot[full_24])
            vs_2023 = interval(year_boot[only_24] - year_boot[only_23])
            rows.append(
                {
                    "model": model,
                    "version": version,
                    "metric": metric,
                    "2023_only_on_2023": year_point[only_23],
                    "2023_only_on_2024": year_point[only_24],
                    "full_on_2024": year_point[full_24],
                    "vs_full": year_point[only_24] - year_point[full_24],
                    "vs_full_low": vs_full[0],
                    "vs_full_high": vs_full[1],
                    "vs_2023": year_point[only_24] - year_point[only_23],
                    "vs_2023_low": vs_2023[0],
                    "vs_2023_high": vs_2023[1],
                }
            )
year_results = pd.DataFrame(rows)
year_results.to_csv(OUT_DIR / "year_check.csv", index=False)
common.show_scores(year_results)
