# Pre-registration
Created: 2026-11-30
Scope: Everything fixed before the test set is opened: the bootstrap, the fairness statistics, the recalibrator, the model the paper recommends and the two robustness checks. Settles the open decisions in `2026-11-27-draft-feedback-remaining-steps.md`.

## Models

The baseline, the lasso, the decision tree and XGBoost, at the settings already chosen in CV. No more tuning.

## Bootstrap

- Paired: resample the 100,000 test stays with replacement, score every model on the same resample, and repeat 1,000 times.
- Report 95% percentile intervals for AUC, Brier and each model's difference from the baseline. A difference whose interval includes zero is a tie.
- Group results resample within each group.

## Recalibrator

- Platt and isotonic are both reported everywhere.
- Platt is used for the headline precision, recall and fairness numbers. The out-of-fold risks of the baseline and XGBoost are already close to calibrated (no risk decile off by more than 0.6 points), so the simpler correction is enough, and it leaves AUC unchanged.

## Fairness statistics

- **Per group:** observed long-stay rate minus mean predicted risk (Platt), with its bootstrap interval. A positive value means the model underpredicts that group. The groups are those in `common.GROUPS`.
- **Payer contrast:** the Medicaid gap minus the commercial gap.
- **Race contrast:** the Black/African American gap minus the White gap.
- Computed for every model. Only these two contrasts are confirmatory, and any other comparison is labeled exploratory.

## Recommended model

The model with the best test AUC is the one discussed in the text and recommended. If its bootstrap difference from a simpler model includes zero, the simpler model is recommended instead.

## Robustness checks

- **Diagnosis ablation:** the baseline in 5-fold CV on the same folds, without `ccsr_diagnosis_code`, `apr_mdc_code` and `apr_medical_surgical_description`. Report its AUC and Brier and their differences from the full baseline. Training data only. Shown as a row in the main CV table.
- **2023→2024:** for the baseline and XGBoost, fit on the 2023 training stays, recalibrate on the 2023 recalibration stays, and score the 2024 test stays in the single test run. Drop `discharge_year`. Each model keeps its chosen settings without retuning. Those settings were chosen with 2024 training stays included, a small leak in the model's favor that the paper notes.
