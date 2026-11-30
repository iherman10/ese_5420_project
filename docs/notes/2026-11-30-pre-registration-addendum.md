# Pre-registration Addendum
Created: 2026-11-30
Scope: Choices in `analysis/comparison.py` that `2026-11-30-pre-registration.md` doesn't cover, fixed before the test set is opened. Everything in that note stands.

## Recommended model

- From simplest to most complex: baseline, lasso, decision tree, XGBoost.
- If several models tie with the best, the simplest of them is recommended.
- "Tie" means the 95% interval of the AUC difference from the best model includes zero.

## 2023→2024 check

- **Headline:** the 2023-only model on the 2024 test stays, minus the same model on the 2023 test stays. This isolates the change between years.
- **Also reported:** the 2023-only model minus the full model, on the 2024 test stays. It's paired, but it mixes the year change with having half the training data.
- **Metrics:** AUC, Brier and the calibration gap (observed rate minus mean predicted risk), each for raw and Platt risks.
- **Bootstrap:** 1,000 replicates, resampling the test stays within each year. Seeded from `SeedSequence([42, 2024])`.

## Exploratory

AUC and Brier by group are exploratory. The confirmatory fairness results are the per-group calibration gaps and the two contrasts.

## Figures

Calibration curves use 10 bins at the deciles of predicted risk, with axes sized to the data.
