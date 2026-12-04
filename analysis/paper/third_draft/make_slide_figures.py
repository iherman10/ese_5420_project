"""Charts for the 5-minute talk (`presentation_outline.md`).

These are slide-size versions of the paper's figures, with larger fonts and fewer panels,
plus two context charts. Model results come from the saved results in `results/`, as in
`make_figures.py`; nothing is fitted or scored. The cohort is rebuilt with `common` for the
context charts, the bed-days share and the test labels. Decisions are in
`docs/notes/2026-12-04-presentation.md`.

Writes PNGs to `analysis/paper/third_draft/slide_figures/` and prints the numbers the slides
quote. Run from anywhere in the repo:

    uv run python analysis/paper/third_draft/make_slide_figures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_figures as paper  # noqa: E402  (also moves to the repo root)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from analysis import common  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "slide_figures"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#BBBBBB"
LABELS = {name: label for _, name, label in paper.MODELS}


def style():
    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 200,
        }
    )


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def los_histogram(cohort):
    """Share of stays by length of stay, days 1–30 and 31+, with long stays shaded. Also
    prints the summary numbers and the long stays' share of bed-days."""
    los = cohort["los"]
    print(f"LOS: min {los.min()}, mode {los.mode()[0]}, median {los.median():.0f}, "
          f"mean {los.mean():.1f}")
    print(f"Long-stay rate {cohort['y'].mean():.1%}; long stays' share of bed-days "
          f"{los[cohort['y'] == 1].sum() / los.sum():.1%}")
    shares = los.clip(upper=31).value_counts(normalize=True).sort_index()
    days = shares.index.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(days, 100 * shares.to_numpy(), width=0.85,
           color=np.where(days >= 8, ORANGE, BLUE))
    ax.axvline(7.5, color="0.25", linestyle="--", linewidth=1.5)
    ax.text(8, 0.93 * 100 * shares.max(), "Long stay: more than 7 days", color=ORANGE)
    ax.set_xticks([1, 7, 14, 21, 28, 31], ["1", "7", "14", "21", "28", "31+"])
    ax.set_xlabel("Length of stay (days)")
    ax.set_ylabel("Share of stays (%)")
    save(fig, "los_histogram.png")


def group_rates(cohort):
    """Long-stay rate for the payer and race groups, with the overall rate for reference."""
    rows = []
    for column in ["payment_typology_1", "race"]:
        for group, levels in common.GROUPS[column].items():
            rate = cohort.loc[cohort[column].isin(levels), "y"].mean()
            rows.append((paper.short_group(group), rate))
    overall = cohort["y"].mean()
    print("Long-stay rate by group: "
          + ", ".join(f"{group} {rate:.1%}" for group, rate in rows))
    positions = [0, 1, 2, 3.6, 4.6, 5.6]  # a gap between payer and race
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(positions, [100 * rate for _, rate in rows], color=[BLUE] * 3 + [ORANGE] * 3,
            height=0.75)
    for y, (_, rate) in zip(positions, rows):
        ax.text(100 * rate - 0.4, y, f"{100 * rate:.1f}%", va="center", ha="right",
                color="white")
    ax.axvline(100 * overall, color="0.25", linestyle="--", linewidth=1.5, zorder=0)
    ax.text(100 * overall, -0.75, f"All stays {100 * overall:.1f}%", ha="center")
    ax.set_yticks(positions, [group for group, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 32)
    ax.set_xlabel("Long-stay rate (%)")
    save(fig, "group_rates.png")


def test_auc():
    """Each model's test AUC (Platt) with its 95% bootstrap interval."""
    scores = paper.headline_scores()
    names = [name for _, name, _ in paper.MODELS]
    rows = scores.loc[names]
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(names))
    colors = [BLUE if name == paper.FAIRNESS_MODEL else "0.35" for name in names]
    for i, (name, row) in enumerate(rows.iterrows()):
        ax.errorbar(row["auc"], i, xerr=[[row["auc"] - row["auc_low"]],
                                         [row["auc_high"] - row["auc"]]],
                    fmt="o", color=colors[i], markersize=9, capsize=5, linewidth=2)
        ax.text(row["auc_high"] + 0.0015, i, f"{row['auc']:.3f}", va="center",
                color=colors[i])
    ax.set_yticks(y, [LABELS[name] for name in names])
    ax.invert_yaxis()
    ax.set_xlim(0.75, 0.80)
    ax.set_xlabel("Test AUC (95% interval)")
    ax.grid(axis="x", color="0.9")
    save(fig, "test_auc.png")


def calibration(test, predictions):
    """The tree's and XGBoost's test calibration error by risk decile (observed − predicted,
    in points), raw and after Platt scaling. Plotting the error rather than the curves
    makes gaps of a point or two visible."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, name in zip(axes, ["Decision tree", "XGBoost"]):
        for version, label, color, marker in [("raw", "Raw", GREY, "o"),
                                              ("platt", "Platt", BLUE, "s")]:
            observed, predicted = calibration_curve(
                test["y"], predictions[f"{name}|{version}"], n_bins=10, strategy="quantile"
            )
            error = 100 * (observed - predicted)
            ax.plot(np.arange(1, 11), error, color=color, marker=marker, markersize=8,
                    linewidth=2, label=label)
            print(f"{name} {version}: largest decile error {np.abs(error).max():.1f} points")
        ax.axhline(0, color="0.25", linewidth=1.5, zorder=0)
        ax.set_title(LABELS[name])
        ax.set_xticks([1, 5, 10])
        ax.set_xlabel("Risk decile")
        ax.grid(axis="y", color="0.93")
    axes[0].set_ylabel("Observed − predicted (points)")
    axes[0].legend(loc="lower left", frameon=False)
    save(fig, "calibration.png")


def fairness():
    """Every model's two group contrasts (Platt) with 95% intervals; XGBoost and the tree in
    color, the baseline and lasso in grey."""
    contrasts = pd.read_csv(paper.COMPARISON / "fairness_contrasts.csv")
    contrasts = contrasts[contrasts["version"] == paper.HEADLINE]
    names = [name for _, name, _ in paper.MODELS]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for offset, (contrast, color, marker) in zip(
        [-0.15, 0.15],
        [("Medicaid − Commercial", BLUE, "o"), ("Black − White", ORANGE, "s")],
    ):
        rows = contrasts[contrasts["contrast"] == contrast].set_index("model").loc[names]
        for i, (name, row) in enumerate(rows.iterrows()):
            shown = name in ("Decision tree", "XGBoost")
            ax.errorbar(100 * row["difference"], i + offset,
                        xerr=[[100 * (row["difference"] - row["low"])],
                              [100 * (row["high"] - row["difference"])]],
                        fmt=marker, color=color if shown else GREY, markersize=8,
                        capsize=4, linewidth=2,
                        label=contrast.replace("−", "–") if name == "XGBoost" else None)
    ax.axvline(0, color="0.25", linewidth=1.5, zorder=0)
    ax.set_yticks(np.arange(len(names)), [LABELS[name] for name in names])
    ax.invert_yaxis()
    ax.set_xlabel("Gap in observed − predicted (percentage points)\n"
                  "← first group overpredicted     first group underpredicted →")
    ax.grid(axis="x", color="0.93")
    ax.legend(loc="upper right", frameon=False)
    save(fig, "fairness.png")
    print("Group contrasts (points): " + "; ".join(
        f"{row.model} {row.contrast} {100 * row.difference:+.2f} "
        f"({100 * row.low:+.2f}, {100 * row.high:+.2f})"
        for row in contrasts.itertuples()))


def diagnosis():
    """The baseline's CV AUC with and without the diagnosis features."""
    full = pd.read_csv(common.RESULTS_DIR / "baseline_logistic" / "cv_scores.csv")["auc"].mean()
    ablation = pd.read_csv(
        common.RESULTS_DIR / "diagnosis_ablation" / "cv_scores.csv")["auc"].mean()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh([0, 1], [full - 0.5, ablation - 0.5], left=0.5, color=[BLUE, GREY], height=0.6)
    for y, value in enumerate([full, ablation]):
        ax.text(value + 0.005, y, f"{value:.3f}", va="center")
    ax.set_yticks([0, 1], ["With diagnosis", "Without diagnosis"])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.85)
    ax.set_xlabel("Baseline CV AUC (0.5 = chance)")
    save(fig, "diagnosis.png")


def main():
    style()
    OUT_DIR.mkdir(exist_ok=True)
    test_auc()
    fairness()
    diagnosis()

    cohort = common.build_cohort(common.load_raw())
    los_histogram(cohort)
    group_rates(cohort)
    _, _, test = common.split(common.draw_sample(cohort))
    test = common.clean(test)
    predictions = pd.read_parquet(paper.COMPARISON / "test_predictions.parquet")
    assert predictions.index.equals(test.index), "Saved test predictions are out of date"
    calibration(test, predictions)
    print(f"Wrote {sorted(p.name for p in OUT_DIR.iterdir())}")


if __name__ == "__main__":
    main()
