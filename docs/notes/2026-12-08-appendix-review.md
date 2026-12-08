# Appendix review and cross-reference check of the final draft
Created: 2026-12-08
Scope: What the appendix of `analysis/paper/final_draft/draft.tex` should contain, what to change in it, and whether every figure, table, section and appendix reference points at the right target. Line numbers refer to `draft.tex` at commit 4f828db. Nothing in the paper was changed; this note is the plan.

## How the review was done

Four subagents ran in parallel, all read-only, and each checked its numbers against `results/`:

1. **Necessity.** Each appendix element against the main-text claims that rely on it, plus the course rules in `project_requirements.md` and `topic_guide.md`.
2. **Promises and gaps.** Every note in `docs/notes/`, the proposals, the notebooks and `results/`: what the paper promised to report, and what would help a reader without being extraneous.
3. **Cross-references.** A copy of the draft rebuilt in a scratch folder. Every `\label`/`\ref` resolved from the `.aux` files, the PDF link annotations checked, and each reference read against the content of its target.
4. **Data and presentation.** `make_figures.py` read for the three appendix outputs, the appendix pages rendered, and a slimmer group table prototyped.

## Current appendix

| | Content | Main-text pointer |
|---|---|---|
| App. A, "Calibration by group for every model" | Fig. 5 `fig_fairness_all` (per-group calibration curves, Platt, 4 models × 6 groups) and Tab. 4 `tab_groups` (24 rows: model × group, with stays, observed, predicted, obs − pred with CI, AUC, Brier) | l.273 "(Appendix~\ref{app:groups})" only; Fig. 5 and Tab. 4 are never cited directly |
| App. B, "Precision and recall" | Tab. 5 `tab_threshold` (4 rows) | l.248 "(Appendix~\ref{app:threshold})" |

The course rules say only that appendices don't count toward the 6 pages (`project_requirements.md` l.28–30). No content is required there; the AI statement belongs in the acknowledgements, where it already is.

## Findings

### F1. The paper's fairness statistic never appears as numbers (high)

The two confirmatory contrasts, Medicaid − commercial and Black − White, with 95% intervals (Setup l.267–271), appear only as a plot (Fig. 3). Several numbers in the text are read off that plot, or worked out by subtracting rows of Tab. 4:

- the tree's 1.6 / 1.4 points (l.69, 353, 405);
- XGBoost's interval of −0.01 to +1.2 (l.65, 349);
- the "Power" bullet's 1.2 / 0.6 points (l.418).

The tree's intervals, which carry the paper's one positive finding, appear nowhere. Values from `results/comparison/fairness_contrasts.csv`, in points:

| Model | M − C, Platt | B − W, Platt | M − C, isotonic | B − W, isotonic |
|---|---|---|---|---|
| Baseline | +0.45 (−0.15, +1.11) | −0.02 (−0.63, +0.61) | +0.40 (−0.20, +1.04) | −0.06 (−0.68, +0.57) |
| Lasso | +0.49 (−0.12, +1.14) | −0.04 (−0.65, +0.59) | +0.45 (−0.15, +1.10) | −0.10 (−0.71, +0.53) |
| Tree | +1.58 (+0.95, +2.21) | +1.38 (+0.75, +2.02) | +1.62 (+0.97, +2.23) | +1.28 (+0.66, +1.92) |
| XGBoost | +0.58 (−0.01, +1.22) | −0.01 (−0.61, +0.60) | +0.55 (−0.05, +1.18) | −0.04 (−0.63, +0.57) |

These match every number in the text.

### F2. "Both methods are reported" is untrue for the group results (high)

The Setup (l.261) and the pre-registration (`2026-11-30-pre-registration.md`, "Platt and isotonic are both reported everywhere") both say isotonic results are reported. In fact Fig. 3, Fig. 5 and Tab. 4 are all Platt only.

The isotonic columns in F1 fix this. They also back up the pooled-recalibration limitation (l.414–417): even the more flexible map leaves the tree's contrasts clear of zero.

### F3. Pre-registered robustness reporting is missing (medium)

**Year check, second comparison.** The addendum (`2026-11-30-pre-registration-addendum.md`) commits to also reporting the 2023-only model minus the full model on the 2024 test stays. The paper does not. Fig. 4 is the only place the year results appear.

Values from `results/comparison/year_check.csv` (Platt rows), with the source columns given in the header:

| Model, metric | On 2023 (`2023_only_on_2023`) | On 2024 (`2023_only_on_2024`) | 2024 − 2023 (`vs_2023*`) | 2023-only − full, on 2024 (`vs_full*`) |
|---|---|---|---|---|
| Baseline, AUC | 0.7718 | 0.7678 | −0.0040 (−0.0106, +0.0028) | −0.0045 (−0.0054, −0.0035) |
| Baseline, Brier | 0.1449 | 0.1467 | +0.0018 (−0.0010, +0.0044) | +0.0012 (+0.0009, +0.0014) |
| Baseline, obs − pred (pts) | +0.10 | −0.13 | −0.23 (−0.73, +0.25) | −0.23 (−0.25, −0.20) |
| XGBoost, AUC | 0.7858 | 0.7793 | −0.0065 (−0.0129, −0.00002) | −0.0079 (−0.0095, −0.0063) |
| XGBoost, Brier | 0.1410 | 0.1429 | +0.0019 (−0.0007, +0.0046) | +0.0018 (+0.0014, +0.0022) |
| XGBoost, obs − pred (pts) | +0.16 | −0.02 | −0.18 (−0.70, +0.29) | −0.12 (−0.16, −0.07) |

All rows are the CSV's `version == platt` rows (AUC is identical to raw, since Platt is monotone); gaps ×100 for points.

**The year check's caveats.** The pre-registration says the paper "notes" that the 2023-only models keep settings tuned with 2024 training stays included. The paper doesn't say this, and it doesn't say that `discharge_year` is dropped, which leaves 16 features against the "same 17 features" of l.155 and l.176. This was number-checks item #7, skipped as too minor. In the appendix it costs no main-text space and settles a pre-registered promise.

**Diagnosis ablation.** The text gives means only: AUC 0.648, Brier 0.169. The ±SD over folds is 0.6476 ± 0.0015 and 0.1686 ± 0.0003, from `results/diagnosis_ablation/cv_scores.csv`. This is minor; it fits as one sentence or row next to the year table.

### F4. "No simpler model ties with it" is weakly supported (medium)

l.298–300 cites Fig. 1, which shows only differences from the baseline. The direct intervals are:

- XGBoost − lasso: +0.0157 (+0.0144, +0.0170);
- XGBoost − tree: +0.0296 (+0.0273, +0.0317).

They exist only in the printed output of `analysis/comparison.ipynb` (the "Recommended model" cell), not in any CSV.

Also, the lasso's gain over the baseline is +0.0002 (+0.00005, +0.00041). That interval excludes zero, so by the paper's own rule it is not a tie, although l.301 calls it "negligible" (number-checks #8).

### F5. Table 4 is redundant and mixes units (medium)

- Stays and Observed are repeated identically in all four model blocks.
- Predicted is just Observed minus the gap.
- The lasso rows are within 0.03 points of the baseline's.
- Observed and Predicted are proportions (0.213) while obs − pred is in points (+0.16), so the displayed columns don't subtract to the gap.
- The context-only AUC and Brier have no intervals, though `fairness_by_group.csv` holds them (`exploratory_*_low/high`). Their half-widths are about 0.005–0.008 for AUC and 0.002–0.003 for Brier.

Subagent 4 prototyped a groups × models layout that fits the text width at `\footnotesize` (scratch, not kept). It has:

- six group rows, with Stays and Observed (%) shown once;
- four model columns, each holding the gap in points with its CI on a second `\scriptsize` line;
- optionally the two contrast rows from F1 below a `\midrule`.

### F6. Figure 5 is hard to read and shows almost nothing (medium)

- **Too small.** It is drawn 7.0 in wide and shrunk to 5.5 in, so the ticks print at about 5.5 pt and the legend at about 4.7 pt, against 10 pt body text. `fig_calibration` and `fig_differences` are scaled the same way.
- **Gaps invisible.** On a 0–0.8 axis, gaps of 1–2 points can't be seen: all 8 panels look like the diagonal. The only visible feature is the tree's top Commercial decile, about 4 points low. So the figure can't show the tree finding it sits next to.
- **Caption wrong.** "Ten bins" is false: the tree's three payer curves have 9 bins, because tied risks merge two decile edges. Subagent 4 confirmed this from the figure's vector paths. This was number-checks #3, never applied.
- **Can't regenerate.** `plot_fairness_all` needs `results/comparison/test_predictions.parquet`, which is gitignored and absent on this machine. XGBoost's test predictions also can't be rebuilt, because `results/xgboost/model.joblib` is absent. Any redraw (a smaller `figsize`, or a residual plot of `100*(observed − predicted)` against predicted on a ±5-point axis) needs a machine that has that file. The tables need only the CSVs.

### F7. Section B is too thin, and the appendix layout is broken (medium)

**Layout.** On p.7 the "B Precision and recall" heading is stranded at the bottom, under Fig. 5. Tab. 4, which belongs to A, floats to p.8 below that heading. A reader takes Tab. 4 as part of B. p.8 then has about a third of a page blank between Tab. 4 and Tab. 5.

**Order.** The main text cites App. B (l.248) before App. A (l.273), so the letters are out of first-reference order.

**Table 5.** The numbers are sensible: precision 0.406–0.421, recall 0.659–0.710, and the tree's lower recall comes from its tied leaf risks. But no sentence uses them, and the caption doesn't give the flagging rule (risk ≥ 0.2306) or why the table is "for context only".

### F8. The appendix has no prose (low)

Both sections are bare floats. Each needs a 1–3 sentence lead-in saying what is shown, how to read it, and the takeaway.

### F9. Caption and definition details (low)

- **Fig. 3** (l.360): add "Platt", "percentage points" and "95% bootstrap intervals".
- **Figs. 1 and 4:** the captions don't say the error bars are 95% bootstrap intervals. Fig. 4's caption doesn't name its three panels (AUC, Brier, obs − pred).
- **Tab. 4** (l.470): leads with what is excluded rather than what is shown.
- **Primary payer:** the paper never says the payer groups use the primary payer (`payment_typology_1`), while Data lists three payer fields. Add "primary" to the fairness bullet (l.270) or to the group table caption.
- **"Commercial":** figures capitalize it; the text doesn't. Harmless.

## Cross-reference check

Every reference resolves, and every one points at the right float or section.

- **Build.** The rebuild is byte-identical to the committed `draft.pdf`. The log has no undefined or multiply-defined references and no float warnings.
- **Links.** All 13 internal hyperlinks land on the right page.
- **Appendix refs.** They render as "Appendix A" and "Appendix B".
- **Float order.** Floats appear in numbering order, and numbering follows first-reference order. The `\@captype` minipages give Table 3 and Figure 4 the right numbers.
- **Distance.** Every float sits on the same page as its first reference or the next page.
- **Style.** Reference style is consistent: `Figure~`, `Table~`, `Section~`, `Appendix~`.

| Line | Reference | Renders | Status |
|---|---|---|---|
| 162 | "Section~\ref{sec:results} refits the baseline without them" | Section 5 (Robustness item, p.5) | OK |
| 178 | CV AUC "(Section~\ref{sec:setup})" | Section 4 | OK |
| 186 | "Table~\ref{tab:tuning} gives each one's grid" | Table 1 | OK |
| 248 | precision/recall "(Appendix~\ref{app:threshold})" | Appendix B, Table 5 | OK |
| 273 | Medicare, Other Race, group AUC/Brier "(Appendix~\ref{app:groups})" | Appendix A, Table 4 | OK |
| 293 | "Table~\ref{tab:results} summarizes every model" | Table 2 | OK |
| 300 | "no simpler model ties with it … (Figure~\ref{fig:differences})" | Figure 1 | **WEAK**: the figure shows differences from the baseline, not from XGBoost (F4) |
| 318 | Platt within 0.7 points in every decile "(Figure~\ref{fig:calibration})" | Figure 2 | OK; the 0.7 itself comes from Table 3, which could be cited too |
| 322 | isotonic vs Platt decile errors "(Table~\ref{tab:calibration})" | Table 3 | OK |
| 346 | neither XGBoost contrast excludes zero "(Figure~\ref{fig:fairness})" | Figure 3 | OK |
| 355 | pooled recalibration fixed the tree's overall calibration "(Table~\ref{tab:calibration})" | Table 3 (tree 2.6 → 0.7) | OK |
| 376 | 2023-only models "(Figure~\ref{fig:year})" | Figure 4 | OK |
| 418 | XGBoost intervals rule out > 1.2 / 0.6 points "(Figure~\ref{fig:fairness})" | Figure 3 | OK; the numbers are only readable off the plot (F1) |

The following labels are never referenced directly: `fig:fairness-all`, `tab:groups` and `tab:threshold` (reached only through the appendix section refs), and `sec:data`, `sec:methods`, `sec:discussion` and `sec:conclusion`. Unreferenced sections are fine.

## Plan

### What to leave out

These were considered and judged extraneous:

- the psychiatric per-diem appendix (only ever an optional extra, and no analysis exists);
- the full feature table with level counts;
- ROC curves, OOF calibration, tuning curves, the tree diagram and feature importance (listed in the stale `outline.md` but irrelevant to the question);
- the Multi-racial and other-payer groups (outside `common.GROUPS`, and no saved results exist);
- a separate figure for the tree's 9-bin curves.

The cohort flow table (4,322,491 → 3,192,140 with each exclusion's count, from `2026-11-05-data-cohort-split.md` and `baseline_model.ipynb`) is helpful for reproducibility but not needed for the argument. It is **optional**: include it only if the appendix otherwise stays short.

### Proposed appendix structure

The sections are ordered by first main-text reference: l.248, then l.273, then the Robustness paragraph.

**A. Model comparison and precision and recall** (replaces the current B)

- One sentence on XGBoost versus the simpler models, with the F4 intervals and the source `comparison.ipynb`.
- Precision and recall as one sentence, e.g. "Flagging stays whose Platt risk is at least 0.2306, the training long-stay rate, gives precision 0.41–0.42 and recall 0.66–0.71 for every model (XGBoost 0.421 and 0.710); the threshold was not tuned, so these are for context only."
- Keep the 4-row table only if the sentence reads worse. Either way, delete or repurpose `write_threshold_table` in `make_figures.py`.

**B. Calibration by group** (the current A)

- **Lead-in:** the fairness statistic and its sign, that only the tree's contrasts exclude zero under both Platt and isotonic, and that Medicare, Other Race and within-group AUC and Brier are for context.
- **New contrast table** (F1 table, Platt and isotonic). Generate it in `make_figures.py` from `fairness_contrasts.csv`, not typed in. This fixes F1 and F2.
- **Restructured group table** (F5): groups × models; gap in points with CI; Stays and Observed (%) once; Predicted dropped. AUC and Brier go in a small second panel or table, with a caption clause on their interval widths. Rewrite `write_group_table`.
- **Figure 5** stays only with the caption fixed ("up to ten bins … nine for the tree's payer groups, whose tied risks merge two deciles"; "test-set"). The lead-in should say gaps of about one point are too small to see at this scale. Redrawing it (smaller `figsize`, or as a residual plot) needs `test_predictions.parquet`. **Decision for the author:** keep it with the fixed caption, or drop it.

**C. Robustness details** (new)

- The year-check table (F3), with both comparisons.
- One sentence: the 2023-only models drop `discharge_year` (16 features) and keep settings tuned with 2024 training stays included, a small leak in their favor.
- Optionally, the diagnosis ablation's ±SD.

**Layout**

- Put `\clearpage` before `\appendix`.
- Use `\FloatBarrier` (`placeins`) before each appendix `\section`, or `[H]` placement, so no float drifts under the next section's heading (F7).

### Main-text edits these imply

Each must be re-checked against the 6-page limit after rebuilding.

| Line | Change |
|---|---|
| 248 | Keep "(Appendix~\ref{app:threshold})"; it will now render as A. |
| 273 | Change to "(Appendix~\ref{app:groups}, Tables~\ref{tab:contrasts} and~\ref{tab:groups})" or similar. |
| 278 or the Robustness paragraph | Add "(Appendix~\ref{app:robustness})". |
| 300 | Change to "(Table~\ref{tab:results}; Appendix~\ref{app:threshold})". Table 2's XGBoost interval doesn't overlap the others. |
| 353–354 | Optionally add the tree's intervals, "(intervals 0.9–2.2 and 0.7–2.0)". |
| 360 (Fig. 3 caption) | Add "Platt, percentage points, 95% bootstrap intervals; numbers in Table~\ref{tab:contrasts}". |
| 270 | Add "primary" before payer. |

### Code changes in `analysis/paper/final_draft/make_figures.py`

| Change | Needs only CSVs? |
|---|---|
| New writer for the contrast table (`fairness_contrasts.csv`) | yes |
| Rewrite `write_group_table` and add a group AUC/Brier writer (`fairness_by_group.csv`) | yes |
| New writer for the year-check table (`year_check.csv`) | yes |
| Remove or repurpose `write_threshold_table` | yes |
| Redraw `fig_fairness_all` (`figsize`, or a residual plot in `group_curves`) | **no**: needs `test_predictions.parquet` |

The F4 intervals are only in notebook output. Either quote them with `comparison.ipynb` as the source, or have `comparison.py` save them to a CSV, which needs the missing test predictions.
