# Test-Set Results
Created: 2026-11-30
Scope: Results of the one test run (`analysis/comparison.py`), as pre-registered in `2026-11-30-pre-registration.md` and its addendum. Tables and figures are in `results/comparison/`. Intervals are 95% paired bootstrap percentile intervals (1,000 replicates).

## Overall

On the 100,000 test stays, 23.06% long:

| Model | AUC | vs baseline | Brier | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline | 0.7734 (0.7699, 0.7767) | — | 0.1449 | 0.406 | 0.704 |
| Lasso | 0.7736 | +0.0002 (+0.00005, +0.0004) | 0.1448 | 0.407 | 0.704 |
| Decision tree | 0.7597 | −0.0137 (−0.0161, −0.0112) | 0.1465 | 0.407 | 0.659 |
| XGBoost | 0.7893 (0.7860, 0.7925) | +0.0160 (+0.0146, +0.0172) | 0.1403 | 0.421 | 0.710 |

- The test scores match CV closely.
- The lasso's gain is real but tiny, as in CV. Its interval excludes zero, so by the rule it isn't a tie, but 0.0002 AUC doesn't matter in practice. The paper should say both.
- Isotonic lowers AUC by 0.0002–0.0004 for every model. Platt leaves AUC unchanged, as expected.
- **Recommended model: XGBoost.** It has the best AUC, and no simpler model ties with it.

## Fairness (XGBoost, Platt)

The calibration gap is the observed long-stay rate minus the mean predicted risk. A positive gap means the model underpredicts that group.

| Group | Test stays | Gap |
| :--- | :--- | :--- |
| Medicaid | 27,632 | +0.0024 (−0.0015, +0.0063) |
| Commercial | 18,932 | −0.0035 (−0.0078, +0.0011) |
| Medicare | 48,861 | +0.0021 (−0.0014, +0.0058) |
| White | 52,193 | +0.0002 (−0.0029, +0.0033) |
| Black/African American | 19,851 | +0.0001 (−0.0053, +0.0058) |
| Other Race | 26,710 | +0.0027 (−0.0018, +0.0069) |

**Pre-registered contrasts:**

| Model | Medicaid − Commercial | Black − White |
| :--- | :--- | :--- |
| Baseline | +0.0045 (−0.0015, +0.0111) | −0.0002 (−0.0063, +0.0061) |
| Lasso | +0.0049 (−0.0012, +0.0114) | −0.0004 (−0.0065, +0.0059) |
| Decision tree | +0.0158 (+0.0095, +0.0222) | +0.0138 (+0.0075, +0.0202) |
| XGBoost | +0.0058 (−0.0001, +0.0122) | −0.0001 (−0.0061, +0.0060) |

- **No calibration gap by payer or race for the recommended model.**
  - Every group's gap is under 0.4 points, and every interval includes zero.
  - Both contrasts include zero. The intervals rule out a gap larger than about 1.2 points for payer and 0.6 points for race.
  - The by-group calibration curves sit on the diagonal.
- Medicaid − Commercial for XGBoost only just includes zero (lower end −0.0001). Report it as a small, borderline difference, not as proof of no gap.
- **The decision tree has gaps on both contrasts.** It underpredicts Medicaid and Black patients relative to commercial and White patients by about 1.4–1.6 points, even after pooled recalibration. This is the case the pooled-recalibration limitation describes.
- **Exploratory:** AUC within each group is 0.73 (Medicare) to 0.84 (commercial). The groups rank differently, but are calibrated equally.

## 2023→2024 (headline: the 2023-only model, 2024 minus 2023 test stays)

| Model | AUC on 2023 | AUC on 2024 | Difference |
| :--- | :--- | :--- | :--- |
| Baseline | 0.7718 | 0.7678 | −0.0040 (−0.0106, +0.0028) |
| XGBoost | 0.7858 | 0.7793 | −0.0065 (−0.0129, −0.00002) |

- A year later, AUC drops by less than 0.01. For XGBoost the drop only just excludes zero. Brier and the calibration gap don't change detectably (both intervals include zero).
- Against the full model on the same 2024 stays, the 2023-only models lose 0.004 (baseline) and 0.008 (XGBoost) AUC. They underpredict slightly (gap −0.001 to −0.003). This comparison mixes the year change with having half the data.
- **Takeaway:** the models carry over to the next year with little loss.
