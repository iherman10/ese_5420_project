# Appendix changes for the final draft
Created: 2026-12-08
Scope: Which parts of the plan in `2026-12-08-appendix-review.md` are implemented now, how, and what is left as a TODO for the machine that has the saved test predictions.

## Done on this machine (needs only the saved CSVs)

The appendix gets three sections, in the order the main text first cites them.

**A. Model comparison** (label `app:comparison`; replaces "Precision and recall").
- A first draft put these numbers in prose. The author preferred a table, so A is now `tab_comparison.tex` (written by `write_comparison_table`), one row per model:
  - test AUC minus XGBoost's, with its 95% paired bootstrap interval;
  - precision and recall at Platt risk ≥ 0.2306, the training base rate.
- Two sentences lead in: no simpler model ties with XGBoost, and the threshold was not tuned, so precision and recall are for context only.
- Where the AUC differences come from:
  - The baseline row is the negated XGBoost − baseline interval in `test_scores.csv`.
  - The lasso and tree rows exist only in the printed output of `analysis/comparison.ipynb`, cell 19. They are typed into `TYPED_AUC_VS_XGBOOST` in `make_figures.py` and shown in red, with a red TODO under the table.
- `tab_threshold.tex` and `write_threshold_table` are removed.
- The lasso's tiny but non-zero gain over the baseline is not repeated here, since Figure 1 shows it.

**B. Calibration by group** (label `app:groups`).
- A lead-in paragraph explains the statistic and its sign, and the takeaway.
- New `tab_contrasts.tex` (written by `write_contrast_table`, from `fairness_contrasts.csv`): every model's Medicaid − commercial and Black − White contrasts, in points with 95% intervals, for Platt and isotonic. This makes the Setup's "both methods are reported" true for the group results, as the pre-registration promised.
- `tab_groups.tex` is restructured as groups × models.
  - Stays and the observed rate (%) appear once per group.
  - Each cell holds the gap in points, with its interval on a second line.
  - The Predicted column is dropped, since it equals observed minus the gap.
- New `tab_group_scores.tex`: within-group AUC and Brier, for context, with the interval widths stated in the caption.
- Figure 5 is kept as is.
  - Its caption is corrected: up to ten bins, nine for the tree's payer groups.
  - The lead-in says that gaps of about a point are too small to see at this scale.
  - A red TODO in the PDF marks the redraw.

**C. Robustness details** (label `app:robustness`; new).
- New `tab_year.tex` (written by `write_year_table`, from `year_check.csv`, Platt), for the baseline and XGBoost on AUC, Brier and obs − pred. It has:
  - the value on 2023 and on 2024;
  - 2024 − 2023 with its interval;
  - 2023-only minus full model on 2024, with its interval (promised in the pre-registration addendum).
- One sentence each on:
  - the `discharge_year` drop and the tuning leak (promised in the pre-registration);
  - the diagnosis ablation's ±SD over folds.

**Layout.**
- `\clearpage` before the appendix, so it starts on its own page.
- `\FloatBarrier` (`placeins`, loaded without the `section` option so the main text doesn't move) before each appendix section, so no float drifts under the next heading.

**Main-text edits.**
- "primary" payer in the fairness bullet.
- The appendix refs are updated to the new labels.
- l.300 now also cites the comparison appendix.
- The Figure 3 caption gains "Platt", the units, and "95% bootstrap intervals".
- The Robustness paragraph points to Appendix C.

The main text must still fit in 6 pages.

## Left out

These were judged extraneous for the argument: the cohort flow table, the feature table, the psych per-diem idea, ROC and tuning plots, and the small groups.

## TODO on the machine with `results/comparison/test_predictions.parquet`

There are two TODOs, each marked in red in the PDF.

**1. Table 4's AUC column.**
- Have `analysis/comparison.py` save every model's test AUC difference from the recommended model, with its paired bootstrap interval. It could go in `test_scores.csv` as `auc_vs_recommended*` columns, or in a new CSV.
- Re-execute the notebook.
- In `write_comparison_table`, read the saved differences, then delete `TYPED_AUC_VS_XGBOOST` and the red.
- Delete the red TODO under Table 4.

**2. Figure 5.** Redraw `fig_fairness_all.pdf` so the gaps are visible. In `plot_fairness_all` and `group_curves` in `analysis/paper/final_draft/make_figures.py`:

- Plot `100 * (observed − predicted)` per decile against mean predicted risk, for each group.
- Draw a zero line, and share a y-range of about ±5 points across panels.
- Replace `square_calibration_axes` with plain axes and a light grid.
- Label the y-axis "Obs. − pred. (points)".
- Use a `figsize` of about (5.5, 3.2), so the text prints near the size of the body text rather than at about 5 pt.

Then:

- update the Figure 5 caption and the lead-in sentence of Appendix B;
- delete the red TODO in `draft.tex`;
- rerun `make_figures.py`, and check that `tab_calibration.tex` and `fig_calibration.pdf` come out unchanged.
