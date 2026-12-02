# Long-Stay Rates by Fairness Group
Created: 2026-12-02
Scope: The base rates the paper cites for its payer and race groups, and why they come from the whole cohort.

## Decision

- The paper says calibration within groups and equal error rates can't both hold when base rates differ, "as they do here." Until now it gave no numbers for this, and the only by-group rates were the test set's `observed` column in `results/comparison/fairness_by_group.csv`.
- **Source:** the whole cohort (3,192,140 stays), not the test set. The cohort is the population the paper describes, it has far less sampling noise, and the paper already quotes cohort figures (23.1% long).
- **Groups:** the same as the fairness check (`common.GROUPS`). Commercial is Private Health Insurance plus Blue Cross/Blue Shield.
- Computed in `analysis/baseline_model.py`, in the cell "Long-stay rate by fairness group", right after the cohort check.

## Results

| Group | Cohort stays | Long-stay rate |
| :--- | ---: | ---: |
| Medicaid | 885,071 | 21.2% |
| Commercial | 606,811 | 16.0% |
| Medicare | 1,552,298 | 27.3% |
| White | 1,665,761 | 22.5% |
| Black/African American | 633,061 | 26.7% |
| Other Race | 851,659 | 21.5% |

- Medicaid is 5.2 points above commercial, and Black patients 4.2 points above White patients.
- The test-set rates agree to within 0.3 points (21.3%, 15.8%, 26.6%, 22.5%).
- The third draft cites the Medicaid, commercial, Black and White cohort rates in the related-work paragraph.
