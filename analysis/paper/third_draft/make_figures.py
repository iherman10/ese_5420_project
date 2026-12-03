"""Table and figure for the third draft, from saved results.

Reads:

- each model's `cv_scores.csv`, and `results/diagnosis_ablation/cv_scores.csv`
- the comparison notebook's saved test results in `results/comparison/`: `test_scores.csv`,
  `fairness_contrasts.csv` and `test_predictions.parquet` (the table and the forest plot
  need only the CSVs)

The test set was scored once, in `analysis/comparison.py`. This script only re-plots
those saved predictions; it fits and predicts nothing. The test labels come from the
same data, cohort, sample and split steps as every notebook (`analysis/common.py`).

Writes to `analysis/paper/third_draft/figures/`:

- `tab_results.tex`: CV AUC and Brier (mean ± SD over folds), and test AUC and Brier with 95%
  bootstrap intervals, plus the diagnosis ablation's CV row.
- `fig_differences.pdf`: a forest plot of each model's test AUC and Brier minus the
  baseline's, with 95% paired bootstrap intervals.
- `fig_fairness.pdf`: XGBoost's Platt-recalibrated calibration curves by payer and by
  race, and every model's two pre-registered contrasts with intervals.

It also prints each model's largest test-set calibration error across risk deciles,
raw and recalibrated, for the text.

Run from anywhere in the repo:

    uv run python analysis/paper/third_draft/make_figures.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)  # common.RESULTS_DIR and RAW_DIR are relative to the repo root
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from analysis import common  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "figures"
COMPARISON = common.RESULTS_DIR / "comparison"
HEADLINE = "platt"
FAIRNESS_MODEL = "XGBoost"  # the recommended model, from the comparison notebook

# (results folder, name in the comparison results, label in the paper)
MODELS = [
    ("baseline_logistic", "Baseline logistic", "Baseline"),
    ("penalized_logistic", "Lasso logistic", "Lasso"),
    ("decision_tree", "Decision tree", "Tree"),
    ("xgboost", "XGBoost", "XGBoost"),
]

# Okabe-Ito colors with distinct markers, so groups don't rely on color alone.
GROUP_STYLES = [("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^")]
CONTRAST_STYLES = {"Medicaid − Commercial": ("#0072B2", "o"), "Black − White": ("#D55E00", "s")}


def test_labels():
    """The test set's `y` and group columns, indexed by row ID."""
    sample = common.draw_sample(common.build_cohort(common.load_raw()))
    _, _, test = common.split(sample)
    return common.clean(test)


def interval(low, high, digits=4):
    return f"$({low:.{digits}f}, {high:.{digits}f})$"


def mean_sd(values):
    return f"${values.mean():.4f} \\pm {values.std():.4f}$"


def headline_scores():
    """Each model's test scores for the headline (Platt) version, indexed by model name."""
    scores = pd.read_csv(COMPARISON / "test_scores.csv")
    return scores[scores["version"] == HEADLINE].set_index("model")


def write_table(path):
    """CV AUC and Brier (mean ± SD over folds), and test AUC and Brier with their 95%
    bootstrap intervals."""
    scores = headline_scores()
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & CV AUC & CV Brier & Test AUC & Test Brier \\",
        r"\midrule",
    ]
    for folder, name, label in MODELS:
        cv = pd.read_csv(common.RESULTS_DIR / folder / "cv_scores.csv")
        row = scores.loc[name]
        lines.append(
            f"{label} & {mean_sd(cv['auc'])} & {mean_sd(cv['brier'])} & "
            f"${row['auc']:.4f}$ {interval(row['auc_low'], row['auc_high'])} & "
            f"${row['brier']:.4f}$ {interval(row['brier_low'], row['brier_high'])} \\\\"
        )
    ablation = pd.read_csv(common.RESULTS_DIR / "diagnosis_ablation" / "cv_scores.csv")
    lines += [
        r"\midrule",
        f"Baseline, no diagnosis & {mean_sd(ablation['auc'])} & "
        f"{mean_sd(ablation['brier'])} & --- & --- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path.write_text("\n".join(lines).replace("\u2212", "-"))


def style_axes():
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
        }
    )


def plot_fairness(test, predictions, path):
    style_axes()
    fig, axes = plt.subplots(
        1, 3, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.25]}
    )
    risk = predictions[f"{FAIRNESS_MODEL}|{HEADLINE}"]
    y = test["y"]

    top = 0.0
    for ax, (column, title) in zip(axes[:2], [("payment_typology_1", "Payer"), ("race", "Race")]):
        for (group, levels), (color, marker) in zip(common.GROUPS[column].items(), GROUP_STYLES):
            mask = test[column].isin(levels)
            observed, predicted = calibration_curve(
                y[mask], risk[mask], n_bins=10, strategy="quantile"
            )
            top = max(top, observed.max(), predicted.max())
            label = "Black" if group == "Black/African American" else group
            ax.plot(predicted, observed, color=color, marker=marker, markersize=3,
                    linewidth=1.1, label=label)
        ax.set_title(f"{title} ({FAIRNESS_MODEL}, Platt)")
        ax.set_xlabel("Mean predicted risk")
        ax.legend(loc="upper left", frameon=False)
    limit = np.ceil(top * 1.05 * 10) / 10
    for ax in axes[:2]:
        ax.plot([0, limit], [0, limit], color="0.6", linewidth=0.8, linestyle=":")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal")
        ax.grid(color="0.9", linewidth=0.5)
    axes[0].set_ylabel("Observed long-stay rate")

    contrasts = pd.read_csv(COMPARISON / "fairness_contrasts.csv")
    contrasts = contrasts[contrasts["version"] == HEADLINE]
    ax = axes[2]
    names = [name for _, name, _ in MODELS]
    labels = ["Baseline", "Lasso", "Tree", "XGBoost"]
    for offset, (contrast, (color, marker)) in zip([-0.12, 0.12], CONTRAST_STYLES.items()):
        rows = contrasts[contrasts["contrast"] == contrast].set_index("model").loc[names]
        positions = np.arange(len(names)) + offset
        ax.errorbar(
            100 * rows["difference"],
            positions,
            xerr=[100 * (rows["difference"] - rows["low"]), 100 * (rows["high"] - rows["difference"])],
            fmt=marker,
            color=color,
            markersize=3.5,
            capsize=2,
            linewidth=1,
            label=contrast.replace("−", "–"),
        )
    ax.axvline(0, color="0.6", linewidth=0.8, linestyle=":")
    ax.set_yticks(np.arange(len(names)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Gap difference (percentage points)")
    ax.set_title("Pre-registered contrasts (Platt)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    ax.grid(axis="x", color="0.9", linewidth=0.5)

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def signed_tick(x, _):
    """A tick label with an explicit sign and a true minus, and a bare 0 at zero."""
    return "0" if abs(x) < 1e-12 else f"{x:+.3f}".replace("-", "\u2212")


def plot_differences(path):
    """Forest plot of each model's test AUC and Brier minus the baseline's, with 95%
    paired bootstrap intervals. Lower Brier is better, so the arrows point opposite ways."""
    style_axes()
    scores = headline_scores()
    others = [(name, label) for _, name, label in MODELS if name != "Baseline logistic"]
    names = [name for name, _ in others]
    color, marker = GROUP_STYLES[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.5), sharey=True)
    for ax, metric, title, better in [
        (axes[0], "auc", "Test AUC $-$ baseline", "better $\\rightarrow$"),
        (axes[1], "brier", "Test Brier $-$ baseline", "$\\leftarrow$ better"),
    ]:
        rows = scores.loc[names]
        diff = rows[f"{metric}_vs_baseline"]
        ax.errorbar(
            diff,
            np.arange(len(names)),
            xerr=[diff - rows[f"{metric}_vs_baseline_low"],
                  rows[f"{metric}_vs_baseline_high"] - diff],
            fmt=marker,
            color=color,
            markersize=3.5,
            capsize=2,
            linewidth=1,
        )
        ax.axvline(0, color="0.6", linewidth=0.8, linestyle=":")
        ax.set_title(f"{title} (Platt)")
        ax.set_xlabel(better)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(signed_tick))
        ax.grid(axis="x", color="0.9", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(np.arange(len(names)), [label for _, label in others])
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def print_calibration_errors(test, predictions):
    """Largest |observed − predicted| across the 10 risk deciles, per model and version."""
    rows = []
    for _, name, _ in MODELS:
        row = {"model": name}
        for version in ["raw", "platt", "isotonic"]:
            observed, predicted = calibration_curve(
                test["y"], predictions[f"{name}|{version}"], n_bins=10, strategy="quantile"
            )
            row[version] = np.abs(observed - predicted).max()
        rows.append(row)
    print("Largest decile calibration error on the test set:")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    # These need only the saved CSVs.
    OUT_DIR.mkdir(exist_ok=True)
    write_table(OUT_DIR / "tab_results.tex")
    plot_differences(OUT_DIR / "fig_differences.pdf")
    print(f"Wrote {OUT_DIR / 'tab_results.tex'} and {OUT_DIR / 'fig_differences.pdf'}")

    # These need the saved test predictions as well.
    test = test_labels()
    predictions = pd.read_parquet(COMPARISON / "test_predictions.parquet")
    assert predictions.index.equals(test.index), "Saved test predictions are out of date"
    plot_fairness(test, predictions, OUT_DIR / "fig_fairness.pdf")
    print_calibration_errors(test, predictions)
    print(f"Wrote {OUT_DIR / 'fig_fairness.pdf'}")


if __name__ == "__main__":
    main()
