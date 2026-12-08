"""Table and figure for the final draft, from saved results.

Reads:

- each model's `cv_scores.csv`, and `results/diagnosis_ablation/cv_scores.csv`
- the comparison notebook's saved test results in `results/comparison/`: `test_scores.csv`,
  `fairness_contrasts.csv`, `fairness_by_group.csv`, `year_check.csv` and
  `test_predictions.parquet` (the tables and the forest plot need only the CSVs)

The test set was scored once, in `analysis/comparison.py`. This script only re-plots
those saved predictions; it fits and predicts nothing. The test labels come from the
same data, cohort, sample and split steps as every notebook (`analysis/common.py`).

Writes to `analysis/paper/final_draft/figures/`:

- `tab_results.tex`: CV AUC and Brier (mean ± SD over folds), and test AUC and Brier with
  95% bootstrap intervals.
- `fig_differences.pdf`: a forest plot of each model's test AUC and Brier minus the
  baseline's, with 95% paired bootstrap intervals.
- `tab_calibration.tex`: each model's largest test-set calibration error across risk deciles,
  raw, Platt and isotonic, in percentage points (read off the same curves as the figure).
- `fig_calibration.pdf`: one panel per model, its raw, Platt and isotonic calibration curves.
- `fig_fairness.pdf`: every model's two group contrasts with intervals.
- `fig_year_check.pdf`: the 2023-trained baseline's and XGBoost's change in AUC, Brier and
  overall observed − predicted from 2023 to 2024 test stays, with intervals.
- Appendix: `tab_comparison.tex` (each model's test AUC minus XGBoost's, and its precision
  and recall at the base-rate threshold), `tab_contrasts.tex` (every model's two group contrasts, Platt and isotonic),
  `tab_groups.tex` (every group's observed − predicted, Platt), `tab_group_scores.tex` (the
  context-only AUC and Brier within each group), `fig_fairness_all.pdf` (every model's Platt
  curves by payer and race) and `tab_year.tex` (the 2023→2024 check's numbers).

Run from anywhere in the repo:

    uv run python analysis/paper/final_draft/make_figures.py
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


# Each simpler model's test AUC minus XGBoost's, with its 95% paired bootstrap interval, as
# printed by analysis/comparison.ipynb ("Recommended model" cell, XGBoost minus each model,
# negated here). Not saved to a CSV, so typed in and shown in red in the paper.
# TODO (needs test_predictions.parquet): have comparison.py save every model's AUC difference
# from the recommended model, read it here, and drop this constant and the red in the table.
TYPED_AUC_VS_XGBOOST = {
    "Lasso logistic": (-0.01574, -0.01703, -0.01440),
    "Decision tree": (-0.02961, -0.03171, -0.02732),
}


def write_comparison_table(path):
    """Appendix: each model's test AUC minus XGBoost's (Platt; 95% paired bootstrap interval),
    and its test precision and recall at the base-rate threshold."""
    scores = headline_scores()
    xgb = scores.loc["XGBoost"]
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & Test AUC $-$ XGBoost & Precision & Recall \\",
        r"\midrule",
    ]
    for _, name, label in MODELS:
        row = scores.loc[name]
        if name == "XGBoost":
            diff = "---"
        elif name == "Baseline logistic":
            # Baseline − XGBoost is the negated XGBoost − baseline, whose interval is saved.
            v, lo, hi = (-xgb[f"auc_vs_baseline{s}"] for s in ["", "_high", "_low"])
            diff = f"${v:.4f}$ $({lo:.4f}, {hi:.4f})$"
        else:
            v, lo, hi = TYPED_AUC_VS_XGBOOST[name]
            diff = r"\textcolor{red}{" + f"${v:.4f}$ $({lo:.4f}, {hi:.4f})$" + "}"
        lines.append(f"{label} & {diff} & ${row['precision']:.3f}$ & ${row['recall']:.3f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines))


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
    lines += [r"\bottomrule", r"\end{tabular}", ""]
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


FEATURES = [("payment_typology_1", "Payer"), ("race", "Race")]
VERSION_STYLES = [
    ("raw", "Raw", "#999999", "o"),
    ("platt", "Platt", "#0072B2", "s"),
    ("isotonic", "Isotonic", "#D55E00", "^"),
]


def short_group(group):
    return "Black" if group == "Black/African American" else group


def finish_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def square_calibration_axes(ax, limit):
    """Diagonal reference, equal limits and a light grid on a calibration panel."""
    ax.plot([0, limit], [0, limit], color="0.6", linewidth=0.8, linestyle=":")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal")
    ax.grid(color="0.9", linewidth=0.5)
    finish_axes(ax)


def group_curves(ax, test, risk, column):
    """Plot one group's calibration curve per group of `column`; return the largest value."""
    top = 0.0
    for (group, levels), (color, marker) in zip(common.GROUPS[column].items(), GROUP_STYLES):
        mask = test[column].isin(levels)
        observed, predicted = calibration_curve(
            test["y"][mask], risk[mask], n_bins=10, strategy="quantile"
        )
        top = max(top, observed.max(), predicted.max())
        ax.plot(predicted, observed, color=color, marker=marker, markersize=2.5,
                linewidth=1, label=short_group(group))
    return top


def plot_calibration(test, predictions, path):
    """One panel per model: its raw, Platt and isotonic calibration curves on the test set."""
    style_axes()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7.0, 2.1), sharey=True)
    curves, top = {}, 0.0
    for _, name, _ in MODELS:
        for version, *_ in VERSION_STYLES:
            observed, predicted = calibration_curve(
                test["y"], predictions[f"{name}|{version}"], n_bins=10, strategy="quantile"
            )
            curves[name, version] = (predicted, observed)
            top = max(top, observed.max(), predicted.max())
    limit = np.ceil(top * 1.05 * 10) / 10
    for ax, (_, name, label) in zip(axes, MODELS):
        for version, version_label, color, marker in VERSION_STYLES:
            predicted, observed = curves[name, version]
            ax.plot(predicted, observed, color=color, marker=marker, markersize=2.5,
                    linewidth=1, label=version_label)
        ax.set_title(label)
        ax.set_xlabel("Mean predicted risk")
        square_calibration_axes(ax, limit)
    axes[0].set_ylabel("Observed long-stay rate")
    axes[0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def zero_line(ax, label=None):
    """A solid dark reference line at zero, drawn behind the points; `label` names it above
    the axes (used in one panel per figure). Call after `set_title`: every panel's title is
    raised by the same amount, so titles stay level across a figure."""
    ax.axvline(0, color="0.25", linewidth=1, zorder=0)
    if label:
        ax.text(0, 1.03, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6, color="0.25")
    ax.set_title(ax.get_title(), pad=13)


def plot_contrasts(ax):
    """Every model's two group contrasts (Platt), with 95% bootstrap intervals."""
    contrasts = pd.read_csv(COMPARISON / "fairness_contrasts.csv")
    contrasts = contrasts[contrasts["version"] == HEADLINE]
    names = [name for _, name, _ in MODELS]
    for offset, (contrast, (color, marker)) in zip([-0.12, 0.12], CONTRAST_STYLES.items()):
        rows = contrasts[contrasts["contrast"] == contrast].set_index("model").loc[names]
        ax.errorbar(
            100 * rows["difference"],
            np.arange(len(names)) + offset,
            xerr=[100 * (rows["difference"] - rows["low"]), 100 * (rows["high"] - rows["difference"])],
            fmt=marker,
            color=color,
            markersize=3.5,
            capsize=2,
            linewidth=1,
            label=contrast.replace("−", "–"),
        )
    ax.set_yticks(np.arange(len(names)), [label for _, _, label in MODELS])
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta$ observed $-$ predicted (percentage points)")
    # Positive: Medicaid (Black) risk is underpredicted relative to commercial (White) risk.
    for x, align, text in [
        (0, "left", "$\\leftarrow$ Medicaid/Black overpredicted"),
        (1, "right", "Medicaid/Black underpredicted $\\rightarrow$"),
    ]:
        ax.text(x, -0.36, text, transform=ax.transAxes, ha=align, va="top", fontsize=6)
    ax.set_title("Group contrasts (Platt)")
    zero_line(ax, "no difference")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.47), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    ax.grid(axis="x", color="0.9", linewidth=0.5)
    finish_axes(ax)


def plot_fairness(path):
    """Every model's two group contrasts (Platt), with 95% bootstrap intervals."""
    style_axes()
    fig, ax = plt.subplots(figsize=(4.2, 2.95))
    plot_contrasts(ax)
    fig.tight_layout()
    # The legend sits below the axes, outside what tight_layout fits, so crop to the drawing.
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_fairness_all(test, predictions, path):
    """Appendix: every model's Platt curves, payer and race as rows, models as columns."""
    # TODO (needs test_predictions.parquet; see docs/notes/2026-12-08-appendix-changes.md):
    # plot 100 * (observed - predicted) per decile against mean predicted risk on a shared
    # ~±5-point y-axis with a zero line, so the group gaps are visible, and shrink figsize
    # to about (5.5, 3.2) so the text prints near body size.
    style_axes()
    fig, axes = plt.subplots(2, len(MODELS), figsize=(7.0, 3.9), sharex=True, sharey=True)
    top = 0.0
    for col, (_, name, label) in enumerate(MODELS):
        risk = predictions[f"{name}|{HEADLINE}"]
        for row, (column, title) in enumerate(FEATURES):
            ax = axes[row, col]
            top = max(top, group_curves(ax, test, risk, column))
            ax.set_title(f"{label}, {title.lower()}")
            if col == 0:
                ax.set_ylabel("Observed rate")
                ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.2,
                          borderaxespad=0.1, labelspacing=0.2)
            if row == 1:
                ax.set_xlabel("Mean predicted risk")
    limit = np.ceil(top * 1.05 * 10) / 10
    for ax in axes.flat:
        square_calibration_axes(ax, limit)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def signed(value, digits):
    """A signed value, with more digits when it would otherwise round to zero."""
    while value != 0 and round(value, digits) == 0:
        digits += 1
    return f"{value:+.{digits}f}"


def change(row, column, scale=1.0, digits=4):
    """A change and its 95% interval, e.g. (`$-0.007$`, `$(-0.013, -0.00002)$`)."""
    v, lo, hi = (scale * row[f"{column}{suffix}"] for suffix in ["", "_low", "_high"])
    return f"${signed(v, digits)}$", f"$({signed(lo, digits)}, {signed(hi, digits)})$"


def print_ablation():
    """The baseline's CV AUC and Brier with and without the diagnosis features, for the text
    (a CV mean with no interval, so it is not plotted)."""
    full = pd.read_csv(common.RESULTS_DIR / "baseline_logistic" / "cv_scores.csv")
    ablation = pd.read_csv(common.RESULTS_DIR / "diagnosis_ablation" / "cv_scores.csv")
    print(f"Baseline CV, full -> no diagnosis: AUC {full['auc'].mean():.3f} -> "
          f"{ablation['auc'].mean():.3f}, Brier {full['brier'].mean():.3f} -> "
          f"{ablation['brier'].mean():.3f}")
    print(f"No-diagnosis baseline CV (mean ± SD): AUC {mean_sd(ablation['auc'])}, "
          f"Brier {mean_sd(ablation['brier'])}")


def plot_year_check(path):
    """Stacked forest plots, one panel per metric, sized to sit beside the text, of the 2023-trained baseline's and XGBoost's change in AUC, Brier and
    overall observed − predicted from 2023 to 2024 test stays (Platt), with 95% bootstrap
    intervals. Also prints each model's AUC on both years, for the text."""
    style_axes()
    checks = pd.read_csv(COMPARISON / "year_check.csv")
    checks = checks[checks["version"] == HEADLINE].set_index(["model", "metric"])
    models = [("Baseline logistic", "Baseline"), ("XGBoost", "XGBoost")]
    color, marker = GROUP_STYLES[0]
    fig, axes = plt.subplots(3, 1, figsize=(2.5, 2.85))
    for ax, metric, title, scale, digits, xlabel in [
        (axes[0], "auc", "$\\Delta$ AUC", 1, 3, "better $\\rightarrow$"),
        (axes[1], "brier", "$\\Delta$ Brier", 1, 3, "$\\leftarrow$ better"),
        (axes[2], "gap", "$\\Delta$ observed $-$ predicted", 100, 1, "percentage points"),
    ]:
        rows = pd.DataFrame([checks.loc[(name, metric)] for name, _ in models])
        diff = scale * rows["vs_2023"].astype(float)
        low = scale * rows["vs_2023_low"].astype(float)
        high = scale * rows["vs_2023_high"].astype(float)
        ax.errorbar(diff, np.arange(len(models)), xerr=[diff - low, high - diff], fmt=marker,
                    color=color, markersize=3.5, capsize=2, linewidth=1)
        ax.set_title(title)
        zero_line(ax, "no change" if ax is axes[0] else None)
        if ax is not axes[0]:
            ax.set_title(title, pad=4)  # only the top panel carries the "no change" label
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, pos, d=digits: signed_tick(x, pos, d))
        )
        ax.grid(axis="x", color="0.9", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_yticks(np.arange(len(models)), [label for _, label in models])
        ax.set_ylim(len(models) - 0.5, -0.5)
    fig.tight_layout(h_pad=1.0)
    fig.savefig(path)
    plt.close(fig)
    for name, label in models:
        auc = checks.loc[(name, "auc")]
        print(f"{label}, 2023-trained AUC: 2023 {auc['2023_only_on_2023']:.3f} -> "
              f"2024 {auc['2023_only_on_2024']:.3f}; change "
              + " ".join(change(auc, "vs_2023", digits=3)))


def stacked(cells):
    """Two table rows: each cell's value, then its interval beneath it in small type. A cell is
    either plain text (left blank on the second row) or a (value, interval) pair."""
    top = " & ".join(c if isinstance(c, str) else c[0] for c in cells) + r" \\"
    bottom = " & ".join(
        "" if isinstance(c, str) else r"{\scriptsize " + c[1] + "}" for c in cells
    ) + r" \\[2pt]"
    return [top, bottom]


def group_rows():
    """Each (column, group) in table order: payer groups, then race groups."""
    return [(column, group) for column, _ in FEATURES for group in common.GROUPS[column]]


def stays(n):
    return f"{int(n):,}".replace(",", "{,}")


def write_contrast_table(path):
    """Appendix: every model's two group contrasts in observed − predicted (percentage points),
    Platt and isotonic, with 95% bootstrap intervals."""
    contrasts = pd.read_csv(COMPARISON / "fairness_contrasts.csv")
    contrasts = contrasts.set_index(["model", "version", "contrast"])
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Platt} & \multicolumn{2}{c}{Isotonic} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"Model & Medicaid $-$ commercial & Black $-$ White & Medicaid $-$ commercial"
        r" & Black $-$ White \\",
        r"\midrule",
    ]
    for _, name, label in MODELS:
        cells = [label]
        for version in ["platt", "isotonic"]:
            for contrast in CONTRAST_STYLES:
                row = contrasts.loc[(name, version, contrast)]
                values = pd.Series({"c": row["difference"], "c_low": row["low"],
                                    "c_high": row["high"]})
                cells.append(change(values, "c", scale=100, digits=2))
        lines += stacked(cells)
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines).replace("\u2212", "-"))


def write_group_table(path):
    """Appendix: every group's stays, observed long-stay rate (%), and each model's observed −
    predicted (percentage points) with its 95% bootstrap interval (Platt)."""
    groups = pd.read_csv(COMPARISON / "fairness_by_group.csv")
    groups = groups[groups["version"] == HEADLINE].set_index(["model", "group"])
    first_model = MODELS[0][1]
    lines = [
        r"\begin{tabular}{lrc" + "c" * len(MODELS) + "}",
        r"\toprule",
        r" & & & \multicolumn{" + str(len(MODELS)) + r"}{c}{Observed $-$ predicted (points)} \\",
        r"\cmidrule(lr){4-" + str(3 + len(MODELS)) + "}",
        r"Group & Stays & Observed (\%) & " + " & ".join(label for _, _, label in MODELS) + r" \\",
        r"\midrule",
    ]
    previous = None
    for column, group in group_rows():
        if previous is not None and column != previous:
            lines.append(r"\midrule")
        previous = column
        base = groups.loc[(first_model, group)]
        cells = [short_group(group), stays(base["stays"]), f"${100 * base['observed']:.1f}$"]
        for _, name, _ in MODELS:
            cells.append(change(groups.loc[(name, group)], "gap", scale=100, digits=2))
        lines += stacked(cells)
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines).replace("\u2212", "-"))


def write_group_scores_table(path):
    """Appendix: the context-only AUC and Brier within each group (Platt). Prints the range of
    their 95% interval half-widths, for the caption."""
    groups = pd.read_csv(COMPARISON / "fairness_by_group.csv")
    groups = groups[groups["version"] == HEADLINE].set_index(["model", "group"])
    lines = [
        r"\begin{tabular}{l" + "c" * len(MODELS) + "}",
        r"\toprule",
        r"Group & " + " & ".join(label for _, _, label in MODELS) + r" \\",
        r"\midrule",
    ]
    previous = None
    for column, group in group_rows():
        if previous is not None and column != previous:
            lines.append(r"\midrule")
        previous = column
        cells = [short_group(group)]
        for _, name, _ in MODELS:
            row = groups.loc[(name, group)]
            cells.append(f"${row['exploratory_auc']:.3f}$ / ${row['exploratory_brier']:.3f}$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines))
    for metric in ["auc", "brier"]:
        half = (groups[f"exploratory_{metric}_high"] - groups[f"exploratory_{metric}_low"]) / 2
        print(f"Group {metric} 95% half-widths: {half.min():.4f} to {half.max():.4f}")


def write_year_table(path):
    """Appendix: the 2023-trained baseline's and XGBoost's AUC, Brier and overall observed −
    predicted (Platt) on 2023 and 2024 test stays; the change from 2023 to 2024; and the
    2023-trained model minus the full model on 2024 test stays, with 95% bootstrap intervals."""
    checks = pd.read_csv(COMPARISON / "year_check.csv")
    checks = checks[checks["version"] == HEADLINE].set_index(["model", "metric"])
    lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model & Metric & On 2023 & On 2024 & 2024 $-$ 2023 & 2023-only $-$ full, on 2024 \\",
    ]
    for name, label in [("Baseline logistic", "Baseline"), ("XGBoost", "XGBoost")]:
        lines.append(r"\midrule")
        for metric, metric_label, scale, digits in [
            ("auc", "AUC", 1, 4),
            ("brier", "Brier", 1, 4),
            ("gap", r"Obs.\ $-$ pred.\ (points)", 100, 2),
        ]:
            row = checks.loc[(name, metric)]
            fmt = (lambda v: f"${signed(scale * v, digits)}$") if metric == "gap" else (
                lambda v: f"${v:.{digits}f}$")
            cells = [label if metric == "auc" else "", metric_label,
                     fmt(row["2023_only_on_2023"]), fmt(row["2023_only_on_2024"]),
                     change(row, "vs_2023", scale=scale, digits=digits),
                     change(row, "vs_full", scale=scale, digits=digits)]
            lines += stacked(cells)
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines).replace("\u2212", "-"))


def signed_tick(x, _, digits=3):
    """A tick label with an explicit sign and a true minus, and a bare 0 at zero."""
    return "0" if abs(x) < 1e-12 else f"{x:+.{digits}f}".replace("-", "\u2212")


def plot_differences(path):
    """Forest plot of each model's test AUC and Brier minus the baseline's, with 95%
    paired bootstrap intervals. Lower Brier is better, so the arrows point opposite ways."""
    style_axes()
    scores = headline_scores()
    others = [(name, label) for _, name, label in MODELS if name != "Baseline logistic"]
    names = [name for name, _ in others]
    color, marker = GROUP_STYLES[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.65), sharey=True)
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
        ax.set_title(f"{title} (Platt)")
        zero_line(ax, "no difference" if ax is axes[0] else None)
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


def write_calibration_table(test, predictions, path):
    """Each model's largest |observed − predicted| across the 10 test-set risk deciles, raw,
    Platt and isotonic, in percentage points: the farthest point from the diagonal on each
    curve in `fig_calibration.pdf`."""
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & Raw & Platt & Isotonic \\",
        r"\midrule",
    ]
    for _, name, label in MODELS:
        cells = []
        for version in ["raw", "platt", "isotonic"]:
            observed, predicted = calibration_curve(
                test["y"], predictions[f"{name}|{version}"], n_bins=10, strategy="quantile"
            )
            cells.append(f"${100 * np.abs(observed - predicted).max():.1f}$")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines))


def main():
    # These need only the saved CSVs.
    OUT_DIR.mkdir(exist_ok=True)
    write_table(OUT_DIR / "tab_results.tex")
    plot_year_check(OUT_DIR / "fig_year_check.pdf")
    print_ablation()
    write_comparison_table(OUT_DIR / "tab_comparison.tex")
    write_contrast_table(OUT_DIR / "tab_contrasts.tex")
    write_group_table(OUT_DIR / "tab_groups.tex")
    write_group_scores_table(OUT_DIR / "tab_group_scores.tex")
    write_year_table(OUT_DIR / "tab_year.tex")
    plot_differences(OUT_DIR / "fig_differences.pdf")
    plot_fairness(OUT_DIR / "fig_fairness.pdf")

    # These need the saved test predictions as well, which only some machines have.
    if not (COMPARISON / "test_predictions.parquet").exists():
        print("No saved test predictions: kept the existing fig_calibration.pdf, "
              "fig_fairness_all.pdf and tab_calibration.tex")
        return
    test = test_labels()
    predictions = pd.read_parquet(COMPARISON / "test_predictions.parquet")
    assert predictions.index.equals(test.index), "Saved test predictions are out of date"
    plot_calibration(test, predictions, OUT_DIR / "fig_calibration.pdf")
    plot_fairness_all(test, predictions, OUT_DIR / "fig_fairness_all.pdf")
    write_calibration_table(test, predictions, OUT_DIR / "tab_calibration.tex")
    print(f"Wrote {sorted(p.name for p in OUT_DIR.iterdir())}")


if __name__ == "__main__":
    main()
