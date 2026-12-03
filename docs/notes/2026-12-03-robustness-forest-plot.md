# Robustness exhibit as a forest plot
Created: 2026-12-03
Scope: Replaces the robustness table in the third draft's Results with a forest plot of the year check. Supersedes the "Robustness" bullet of `2026-12-03-results-section-layout.md`.

- **What:** a forest plot in Figure 1's style. Rows are the baseline and XGBoost, both trained on 2023 stays only. Panels are ΔAUC, ΔBrier and Δ overall observed − predicted (percentage points), each 2024 test stays minus 2023 test stays (Platt), with 95% bootstrap intervals and a zero line. All from the saved `year_check.csv`.
- **Why:** the table mixed two checks whose "before" and "after" meant different things (2023 vs 2024 test stays; baseline with vs without diagnosis features), and a plotted interval shows directly whether it crosses zero.
- **No-diagnosis check:** stays in the prose only. It is a cross-validated mean with no interval, and its −0.126 AUC change would flatten the year intervals on a shared axis.
- **No table beside the plot:** a table of the deltas would repeat the plot. The AUC levels (2023 and 2024) go in the prose.
- The calibration-gap change moves from the prose into the plot's third panel.
