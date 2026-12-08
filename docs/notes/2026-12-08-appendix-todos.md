# Appendix TODOs done
Created: 2026-12-08
Scope: How the two TODOs in `2026-12-08-appendix-changes.md` (Table 4's AUC column, Figure 5) are implemented.

**Table 4's AUC column.**
- `analysis/comparison.py` writes `results/comparison/auc_vs_recommended.csv` in its "Recommended model" cell. It has one row per model: test AUC minus the recommended model's (Platt), with its 95% paired bootstrap interval from the saved `bootstrap.parquet`. The recommended model's row is zero.
- `write_comparison_table` reads it for every row, so `TYPED_AUC_VS_XGBOOST`, the red and the TODO under the table go.

**Figure 5.**
- Each panel plots `100 * (observed − predicted)` per decile within group against mean predicted risk, with a zero line, a light grid, a shared y-range of ±5 points and the y-label "Obs. − pred. (points)".
- `figsize` about (5.5, 3.2).
- Caption and Appendix B lead-in describe the new axes; the red TODO goes.
- `tab_calibration.tex` and `fig_calibration.pdf` must come out unchanged.
