# Robustness Check Results
Created: 2026-11-30
Scope: Results of the diagnosis ablation and the 2023-only fits from `analysis/robustness_checks.py`, as designed in `2026-11-30-pre-registration.md`. Training and recalibration data only, with no test set.

## Diagnosis ablation

The baseline in 5-fold CV on the baseline's folds (checked stay by stay), without `ccsr_diagnosis_code`, `apr_mdc_code` and `apr_medical_surgical_description`. That leaves 14 features.

| Model | CV AUC | Brier |
| :--- | :--- | :--- |
| Full baseline | 0.7734 | 0.1447 |
| Without diagnosis | 0.6476 | 0.1686 |
| Difference | −0.125 | +0.024 |

- The drop is the same on every fold: AUC −0.125 to −0.127, Brier +0.024.
- Without diagnosis, the Brier score is barely better than predicting the base rate for everyone (about 0.177).
- Most of the model's ranking ability comes from the discharge-coded diagnosis. The draft's "somewhat optimistic" undersells this.
- **For the paper:** 0.648 and 0.773 bracket a real admission-day model, since a doctor has a working diagnosis at admission, just not the coded one. Say this plainly, and add it to the limitations. The ablation goes in the main CV table as a row.

## 2023-only fits

The baseline and XGBoost refit on the 2023 training stays with each model's chosen settings, cloned from the saved final models. `discharge_year` is dropped. Platt and isotonic are fit on the 2023 recalibration stays.

- **Data:** 176,266 training stays (23.09% long) and 19,542 recalibration stays (22.98% long).
- **Saved:** `results/baseline_2023/` and `results/xgboost_2023/`, each with `model.joblib`, `recal_predictions.parquet` and `recalibrators.joblib`. The comparison notebook scores them on the 2024 test stays.

**Sanity check, not a result.** Scored on the 2023 recalibration stays, which neither model trained on:

| Model | AUC, full | AUC, 2023 only | Brier, full | Brier, 2023 only |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | 0.7713 | 0.7683 | 0.1439 | 0.1449 |
| XGBoost | 0.7897 | 0.7845 | 0.1388 | 0.1406 |

Halving the training data costs 0.003–0.005 AUC. A clearly larger drop on the 2024 test stays would point to a change between years rather than less data.
