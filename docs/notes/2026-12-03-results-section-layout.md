# Results section layout (third draft)
Created: 2026-12-03
Scope: Which table or figure carries each Results subsection. No new metrics; everything comes from saved results.

- **Top:** Table 2 shows CV and test AUC and Brier. Precision and recall go to the appendix. The no-diagnosis row moves to the robustness table.
- **Discrimination:** Figure 1, the existing forest plot of test AUC and Brier minus the baseline. Brier sits here as an overall score, not as a calibration measure, because it mixes discrimination and calibration.
- **Calibration overall:** one calibration-curve panel per model, overlaying raw, Platt and isotonic.
- **Calibration by group:** only the all-model forest plot of the pre-registered contrasts. A grid of group curves was too busy for the main text.
- **Robustness:** a table of the 2023→2024 changes in AUC and Brier (with intervals) for the baseline and XGBoost, plus the no-diagnosis CV row. The change in overall calibration gap goes in the prose, so the table fits on single lines.
- **Appendix:** group curves for all four models; a table of every group's gap, AUC and Brier; and a table of precision and recall.
- Tables keep each value and its interval on one line.
- Prose keeps one or two key numbers per paragraph and cites the exhibit.
