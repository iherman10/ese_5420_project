# Calibration error table (third draft)
Created: 2026-12-03
Scope: A small table of each model's largest decile calibration error, placed above the calibration figure.

- **What:** a 4 × 3 table, models by raw, Platt and isotonic. Each cell is the largest |observed − mean predicted| over the 10 quantile bins of that model and version's test predictions, in percentage points.
- **Source:** the same `calibration_curve(..., n_bins=10, strategy="quantile")` call on the same saved test predictions that draws the calibration figure, so each cell is the farthest point from the diagonal in one curve. Nothing is refit; the only changes are the absolute value, the maximum and ×100.
- **Why not the full 4 × 10 per-decile table:** it would cover only one version (or need 12 rows), its columns are not the same patients across models because each model's deciles are cut on its own risk, signed values hide the decile's risk level, and 40 cells invite over-reading of sampling noise.
- The calibration paragraph cites the table for its numbers instead of reading them off the figure.
