# Number checks for the final draft
Created: 2026-12-08
Scope: Every number in `analysis/paper/final_draft/draft.tex` and the tables it inputs, checked against the code and saved results. Line numbers refer to `draft.tex` as of commit d298ddc (the unedited copy of the third draft). The checks changed nothing in the paper; the Outcome column records which fixes were applied afterwards on the `final-edits` branch.

## How the check was done

- Four subagents each took part of the paper: (1) title, abstract, Introduction, Conclusion, Acknowledgments (lines 1–131, 425–450); (2) Data, Methods, Experimental setup (132–279); (3) Results with `tab_results.tex` and `tab_calibration.tex` (280–393); (4) Discussion and both appendix sections with `tab_groups.tex` and `tab_threshold.tex` (394–424, 454–492).
- Each number was traced to `results/` (CSV, parquet, joblib), the constants in `analysis/common.py`, the executed notebook outputs, or recomputed with throwaway scripts that read `results/` and `data/raw/` (cohort and split rebuilt with `analysis.common`). The scripts lived in a temporary scratch folder and were not kept; the tables below name them only to show which numbers were recomputed rather than read from a file.
- Tables and figures: a copy of `make_figures.py` with only its output folder changed was run from the repo root and its output diffed against the committed files.
- Statuses: OK; ROUNDING (true only after rounding, or loosely worded bound); MISMATCH (the text says something the results don't); UNVERIFIABLE (comes from a cited paper; see `2026-12-08-citation-checks.md`).

## Summary

No number in the paper is wrong. Every count, rate, AUC, Brier score, interval, contrast, hyperparameter and setting matches the saved results to the stated rounding, with the right sign and units, and the same quantity agrees everywhere it appears. The items worth fixing are one wrong verbal claim, a few loosely worded bounds, and two captions.

### Items to fix

| # | Line | Status | Problem | Suggested fix | Outcome (2026-12-08) |
|---|---|---|---|---|---|
| 1 | 318–319 | MISMATCH | "Isotonic regression … does no better, and for the logistic models does worse (Table calibration)." In that table isotonic is also worse than Platt for XGBoost (1.0 vs 0.7) and slightly better for the tree (0.6 vs 0.7; unrounded 0.570 vs 0.716). Isotonic's Brier is slightly worse than Platt's for every model. | "Isotonic regression, though more flexible, does no better overall: its largest decile error is larger than Platt's for both logistic models and XGBoost and 0.1 points smaller for the tree, and its Brier score is slightly worse for every model." | **Applied**, without the Brier clause (the paper shows no isotonic Brier scores, and the differences are about 0.0001). |
| 2 | 315–317 | ROUNDING | Platt brings every model "to within 0.7 percentage points … in every decile". Unrounded maxima are 0.716 (tree) and 0.706 (XGBoost). | "to within about 0.7 percentage points" | Not applied. |
| 3 | 462–463 (fig. fairness_all caption) | MISMATCH (minor) | "ten bins at the deciles of predicted risk within each group": the tree's three payer curves have 9 bins, because tied risks merge two decile edges. | "up to ten bins …", or add "(nine for the tree's payer groups, whose tied risks merge two deciles)" | Not applied. |
| 4 | 467 (tab_groups caption) | MISMATCH (wording) | "Every group on the test set": the table leaves out 4,575 stays with other payers (Self-Pay, Managed Care Unspecified, Federal/State/Local/VA, Miscellaneous/Other, Corrections, Unknown) and 1,246 Multi-racial stays; Data (l.139) says race has four categories. | "Each payer and race group compared … ; other payers (4.6% of test stays) and Multi-racial patients (1.2%) are not shown." | **Applied**: "Payer and race groups on the test set (Platt); other payers (4.6\% of test stays) and Multi-racial patients (1.2\%) are not shown." |
| 5 | 189 | ROUNDING | Lasso "drops about 9% of the encoded columns": 8.7% is the cross-validation average; the final refit lasso zeroes 52 of 632 (8.2%). | "about 9% of the encoded columns in cross-validation", or "52 of the 632 encoded columns (8%)" | Not applied. |
| 6 | 191 | ROUNDING | "at most 632 columns" per fold: each fold's encoder gives 607–611 columns (590–594 for the baseline); only the full training set reaches 632. | "about 610 columns" | **Applied** as "about 600 columns" (every fold has 590–611). |
| 7 | 155/176, 273–277 | Incomplete | The 2023-only refits drop `discharge_year` (16 features), against "every model uses the same 17 features". The pre-registration note (`2026-11-30-pre-registration.md`) also said the paper would state that the chosen settings were tuned on training stays from both years; the draft doesn't. | Add "without the discharge-year feature" to check (ii), and "Those settings were tuned on training stays from both years." there or in the limitations. | Skipped: too minor. |
| 8 | 299 | Optional | "The lasso's gain is negligible": +0.0002 AUC, but its interval (+0.00005, +0.00041) excludes zero, so by the paper's own rule it is not a tie with the baseline. | "a negligible +0.0002 AUC" | Not applied. |
| 9 | 297–298 | Optional | "No simpler model ties with it" is true (XGBoost − lasso +0.0157 [0.0144, 0.0170]; − tree +0.0296 [0.0273, 0.0317], from `comparison.ipynb`), but the cited figure shows only differences from the baseline. | Cite the notebook or add the two intervals. | Not applied. |
| 10 | 399–401 | Optional | "would therefore not meaningfully under-plan for Medicaid or Black patients" reads stronger than Results l.347–349 ("a small underprediction for Medicaid patients cannot be ruled out"). | "would under-plan for Medicaid or Black patients by at most about one percentage point" | Not applied. |
| 11 | 76 | Optional | "the baseline's AUC falls from 0.773 to 0.648" uses cross-validated means while the abstract otherwise quotes test AUCs (the baseline's test AUC is also 0.773). | "the baseline's cross-validated AUC falls …" | Not applied. |
| 12 | 284, 358 (captions) | Optional | Results table and fairness figure captions don't say "mean ± SD over 5 folds", "95% bootstrap intervals", or (fairness) "Platt"; all are stated in the Setup. | Add to captions if space allows. | Not applied. |

Two figures from cited papers are checked in the citation note: Hautz's "about one in eight" (l.115) and Zeleke's "within 0.002 AUC" (l.182); both numbers match their sources.

### Regeneration of tables and figures

- `tab_results.tex`, `tab_groups.tex`, `tab_threshold.tex`: byte-identical to the committed files.
- `fig_differences.pdf`, `fig_fairness.pdf`, `fig_year_check.pdf`: content identical (only PDF metadata differs; renders pixel-identical).
- `tab_calibration.tex`, `fig_calibration.pdf`, `fig_fairness_all.pdf`: **could not be regenerated on this machine.** `make_figures.py` needs `results/comparison/test_predictions.parquet`, which is gitignored and not present, and `results/xgboost/` has no `model.joblib`, recalibrators or prediction parquets, so XGBoost's test predictions can't be rebuilt without refitting. Instead: all 12 cells of `tab_calibration.tex` match the 120 curve points stored as vectors in the committed `fig_calibration.pdf` (so the table and figure agree with each other); for the baseline, lasso and tree, Platt test predictions rebuilt from their saved joblibs reproduce `fairness_by_group.csv` and the precision/recall in `test_scores.csv` exactly. XGBoost's calibration numbers could only be checked against the saved CSVs and the figure.

## Claim-by-claim tables

### Title, abstract, Introduction, Conclusion, Acknowledgments

| draft.tex line | quoted claim (short) | paper value | source | status | notes |
|---|---|---|---|---|---|
| 28-37 | title, author, links | no numbers | - | OK | Title and author block contain no numbers. |
| 51, 109, 429 | "more than seven days" / "longer than seven days" | >7 days | analysis/common.py:98 `y = los >= 8` | OK | Integer LOS, so >=8 is the same as >7. |
| 53 | SPARCS records "2023--2024" | 2023-24 | baseline_model.ipynb cohort cell: discharge_year 2024 1,629,492 / 2023 1,562,648 | OK | |
| 54 | cohort of 3,192,140 unplanned admissions | 3,192,140 | baseline_model.ipynb "Cohort: 3,192,140 stays, 23.09% long"; common.py:128 asserts 0.2309 | OK | Matches line 143. |
| 54 | long-stay rate 23.1% | 23.1% | same, 23.09% | OK | Matches line 148. |
| 55, 121, 428 | sample of 500,000 stays | 500,000 | common.py:141 SAMPLE_SIZE; notebook "Sample: 500,000 stays" | OK | |
| 58 | 5-fold cross-validation | 5 | common.py:233 StratifiedKFold(n_splits=5); every cv_scores.csv has folds 1-5 | OK | |
| 58-59 | recalibrated on a held-out set | 40,000 | common.split; notebook "recalibration: 40,000" | OK | |
| 59 | scored once on 100,000 test stays | 100,000 | common.py:144 TEST_SIZE; notebook "test: 100,000" | OK | |
| 59-60 | "bootstrap design" | - | analysis/comparison.py "Paired bootstrap" cell | OK | |
| 56-58 | four models listed (baseline, lasso, tree, XGBoost) | 4 | test_scores.csv has these 4 models | OK | Matches "four models" (line 126). The random forest was only tuned and is not in the paper. |
| 61, 429 | XGBoost AUC 0.789 | 0.789 | test_scores.csv XGBoost/platt auc = 0.78933 | OK | Conclusion says "test AUC 0.789"; consistent. |
| 61-62 | 95% interval 0.786--0.793 | 0.786, 0.793 | auc_low 0.78600, auc_high 0.79255 | OK | 0.79255 rounds to 0.793. |
| 62 | 0.016 above the baseline | +0.016 | auc_vs_baseline 0.015964 (CI 0.0146-0.0172) | OK | Sign correct; matches Results line ~297. |
| 64 | Medicaid - commercial gap difference +0.6 pp | +0.6 | fairness_contrasts.csv XGBoost/platt Medicaid - Commercial difference 0.005840 = +0.584 pp | OK | Units are percentage points (proportion x100), correct. Sign: gap = observed - predicted, so a positive value means Medicaid is relatively underpredicted; the text only reports the value. |
| 65 | interval (-0.01 to +1.2) | -0.01, +1.2 | low -0.000149 = -0.015 pp; high 0.012169 = +1.217 pp | OK | -0.015 rounds to -0.01 or -0.02 depending on the digit after it; -0.01487 gives -0.01. Two decimals here against one decimal elsewhere is deliberate, so the endpoint shows as below zero. Same as Results line ~347. |
| 65 | Black - White -0.01 pp | -0.01 | difference -0.000139 = -0.014 pp | OK | |
| 66 | interval (-0.6 to +0.6) | -0.6, +0.6 | low -0.605 pp, high +0.598 pp | OK | |
| 66-67 | "Both intervals include zero ... no evidence" | - | includes_zero True for both XGBoost/platt rows | OK | |
| 67-70 | tree "calibrated differently even after Platt scaling", underpredicts Medicaid and Black patients by 1.4--1.6 pp | 1.4-1.6 | Decision tree/platt: Medicaid - Commercial +1.584 pp (0.949, 2.215); Black - White +1.381 pp (0.750, 2.021); includes_zero False | OK | Positive means observed exceeds predicted relative to the reference, so "underpredicts ... relative to commercial and White" is the correct direction. Matches Results ("1.6 and 1.4", line ~351) and Discussion line ~403. |
| 75 | trained on 2023, XGBoost loses under 0.01 AUC on 2024 stays | <0.01 | year_check.csv XGBoost auc: vs_2023 -0.0065 (0.786 to 0.779), vs_full -0.0079 | OK | Both readings are under 0.01. The vs_2023 interval reaches -0.0129, so "under 0.01" holds for the point estimate only. That is acceptable for an abstract. |
| 76-77 | baseline AUC falls from 0.773 to 0.648 without diagnosis | 0.773 -> 0.648 | baseline_logistic/cv_scores.csv mean AUC 0.7734; diagnosis_ablation/cv_scores.csv mean AUC 0.6476 | OK | These are cross-validated means. The baseline's test AUC is also 0.7734, so the number is right on either reading. Results (line ~368) says "cross-validated"; the abstract does not. Optional clarity edit below. |
| 77 | "which bounds what is achievable at admission" | - | Discussion line ~410: "between 0.648 ... and 0.773" | OK (wording) | "which" has to mean the pair of values. Read as only 0.648, it would be a lower bound, which is still true. |
| 102-103 | cohort: 21.2% of Medicaid stays long vs 16.0% of commercial | 21.2, 16.0 | baseline_model.ipynb group-rate cell: Medicaid 0.2120, Commercial 0.1596 | OK | Cohort-level as stated (test set: 21.3%, 15.8%). Matches note 2026-12-02. |
| 103-104 | 26.7% of Black vs 22.5% of White | 26.7, 22.5 | Black 0.2672, White 0.2249 | OK | 0.2249 rounds to 22.5. "base rates differ" is true. |
| 115 | diagnoses differ for "about one in eight" emergency patients | 1/8 | external citation hautz2019 | UNVERIFIABLE | Not in the repo; check against Hautz et al. 2019 (they report a diagnostic discrepancy of about 12-13%). |
| 121, 428 | "3.19 million unplanned stays/admissions" | 3.19M | 3,192,140 | OK | |
| 126-127 | four models; AUC, Brier, calibration; paired bootstrap | 4 | test_scores.csv, tab_calibration.tex, comparison.py | OK | |
| 128-129 | "two robustness checks" (diagnosis removal, 2023 train / 2024 score) | 2 | results/diagnosis_ablation, comparison/year_check.csv | OK | |
| 431-432 | tree "with similar overall calibration" underpredicts Medicaid and Black patients | - | tab_calibration.tex Platt column: Tree 0.7, XGBoost 0.7, Baseline 0.7, Lasso 0.6 | OK | True after Platt scaling, where the tree's calibration error equals XGBoost's. Raw, the tree is 2.6 against 0.8. The sentence follows "After Platt scaling", so it is fine. |
| 436-447 | Acknowledgments | no numbers | - | OK | |

### Data, Methods, Experimental setup

| draft.tex line | quoted claim (short) | paper value | source | status | notes |
|---|---|---|---|---|---|
| 136-137 | SPARCS files for 2023 and 2024 | 2023, 2024 | common.py:36-37 DATASETS {2023, 2024} | OK | |
| 137 | stays in all | 4,322,491 | common.py:38 EXPECTED_ROWS 2,125,754 + 2,196,737; methods_cohort.py pooled = 4,322,491 | OK | |
| 138 | no patient identifier | - | raw has 33 columns, none an ID (methods_cohort.py column list) | OK | |
| 139 | age in five bands | 5 | 0-17, 18-29, 30-49, 50-69, 70+ (labels differ by year; unified by common.LABEL_FIXES) | OK | |
| 139 | ZIP cut to three digits | 3 | column `zip_code_3_digits` (common.RENAMES) | OK | |
| 139-140 | race has four categories | 4 | cohort race levels: White 1,665,761; Other Race 851,659; Black 633,061; Multi-racial 41,659 | OK | "Other Race" composition is the publisher's definition, not checkable in data |
| 141 | keep emergency, urgent, trauma | 3 types | common.py KEEP_ADMISSION_TYPES; keeps 3,211,172 (drops 1,111,319 incl. Elective, Newborn, Not Available) | OK | |
| 141 | drop newborns | - | Newborn admission type removed by keep_unplanned; MDC 15 under other types dropped: 10,250 | OK | |
| 142 | drop records with blanked facility | - | common.drop_redacted: 8,606 dropped | OK | |
| 142-143 | drop facilities publisher lists as rehab or life-support | - | common.SPECIALTY_FACILITIES (10 IDs; 5 present after earlier filters); 176 dropped; docs/notes/2026-11-05-data-cohort-split.md:36 | OK | Publisher list itself not checkable from repo |
| 143 | patients who died stay in | - | no disposition filter in build_cohort; 98,675 "Expired" in cohort | OK | |
| 143 | stays left | 3,192,140 | common.check_cohort assert; recomputed 3,192,140 (2023 1,562,648; 2024 1,629,492) | OK | Same as abstract l.54 and "3.19 million" l.121, l.428 |
| 146-147 | y=1 when LOS >= 8, i.e. discharge >= 7 days after admission | 8 / 7 | common.add_target `los >= 8`; 120+ top-code -> 120; min LOS 1 | OK | Equivalence relies on SPARCS LOS = discharge - admission + 1 (min LOS 1 consistent) |
| 148 | share long | 23.1% | cohort mean 0.230881; check_cohort asserts 0.2309 | OK | Same as abstract l.54 |
| 148-149 | random sample of 500,000 | 500,000 | common.SAMPLE_SIZE; draw_sample = simple random sample, seed 42 | OK | |
| 149 | split stratified on y | - | common.split: train_test_split(stratify=y) twice | OK | rates 0.23063 / 0.23063 / 0.23063 |
| 149-150 | train / recal / test | 360,000 / 40,000 / 100,000 | common.py TRAIN/RECAL/TEST_SIZE, assert in split(); recomputed | OK | |
| 150-152 | train for fitting+CV, recal only for recal, test once | - | model notebooks fit on train; fit_recalibrators on recal only; comparison.py scores test; pre-reg note committed (bf677d2, 14:40) before test run (dfddc53, 15:08) on 2026-11-30 | OK | |
| 155 | same 17 categorical features | 17 | common.FEATURES has 17 entries | OK | Except robustness refits (see l.275 item) |
| 155-160 | feature list | - | common.FEATURES: age_group, gender, race, ethnicity, zip_code, payment_typology_1-3, type_of_admission, ED indicator, facility, county, HSA, ccsr_diagnosis_code, apr_mdc_code, apr_medical_surgical_description, discharge_year | OK | one-to-one match |
| 164 | rare levels (<100 training stays) pooled | 100 | common.MIN_STAYS = 100, OneHotEncoder(min_frequency=100) (levels with count < 100 are infrequent) | OK | |
| 165 | blanks kept as own level | - | common.clean fills the 4 BLANK_COLUMNS with "Unknown"; no NaN left in any feature | OK | |
| 165 | 632 columns | 632 | encoder fit on full train: 632; results/penalized_logistic/model.joblib coef shape (1, 632) | OK | |
| 166 | 615 for the baseline | 615 | drop="first" on full train: 615; results/baseline_logistic/model.joblib coef (1, 615); 632-615 = 17 | OK | |
| 166-167 | encoder refit within each CV fold | - | common.encode_folds; baseline_model.py:608 pipeline per fold; robustness_checks.py:87 | OK | |
| 167-171 | excluded post-admission fields | - | FEATURES omits total_charges, total_costs, patient_disposition, apr_drg_*, apr_severity_*, apr_risk_of_mortality, ccsr_procedure_* | OK | (birth_weight, facility_name, op. cert. number also unused, not mentioned; fine) |
| 177-178 | hyperparameters by highest mean CV AUC, refit on whole train | - | penalized_logistic.py:238/272/325; decision_tree.py:261-262/316; xgboost_model.py:347/429 | OK | |
| 182 | within 0.002 AUC of gradient boosting (Zeleke) | 0.002 | external citation; notes only say "nearly tied" | UNVERIFIABLE | Check against Zeleke 2023 Table 4 |
| 186-188 | ridge, EN, lasso all best at C=1 | C=1 | tuning.csv means: best C = 1 for l1_ratio 0, 0.5, 1 | OK | C=1 is the top (weakest-penalty) end of grid |
| 187-188 | tie to four decimals | - | AUC 0.773657 / 0.773667 / 0.773669 -> all 0.7737; Brier 0.144615 / 0.144608 / 0.144601 -> all 0.1446 | OK | |
| 188-189 | lasso marginally best on CV AUC and Brier | - | lasso has highest AUC and lowest Brier at C=1 (above) | OK | |
| 189 | lasso drops about 9% of encoded columns | ~9% | tuning.csv lasso C=1 mean nonzero_coef_share 0.9127 -> 8.7% dropped (CV folds); final refit model.joblib: 52/632 zero = 8.2% | ROUNDING | CV figure rounds to 9%; the reported final model drops 8% |
| 190 | about 288,000 stays per fold | 288,000 | 4/5 of 360,000 = 288,000 exactly (methods_cohort.py fold sizes) | OK | |
| 191 | at most 632 columns | 632 | per-fold encoders: 607-611 columns (full one-hot), 590-594 (baseline) | ROUNDING | true as a bound but fold fits never reach 632 |
| 193 | leaf weight and share at low end of grid | 1, 0.8 | xgboost_model.py:347 CHOSEN; grid {1,10}, {0.8,1.0} | OK | |
| 193-194 | all 12 settings within 0.0023 CV AUC | 12, 0.0023 | tuning_curves.parquet: best mean AUC per setting 0.789968 to 0.787679, spread 0.00229 | OK | |
| 206 | baseline: no hyperparameters | - | LogisticRegression(C=inf) | OK | |
| 208 | penalty grid ridge/EN/lasso, chosen lasso | - | l1_ratio {0, 0.5, 1}; CHOSEN l1_ratio 1.0 | OK | EN is l1_ratio 0.5 (not stated; fine) |
| 209 | C: 11 log-spaced 1e-5 to 1, chosen 1 | 11 | tuning.csv C values: 11 values, half-decade steps 1e-5..1 | OK | |
| 211-212 | alpha grid 0,1e-5,3e-5,1e-4,3e-4; chosen 1e-5 | - | decision_tree tuning.csv ccp_alpha unique values; best mean AUC 0.760153 at (1e-5, 25) | OK | |
| 213-214 | leaf grid 1..800 (10 values); chosen 25 | - | tuning.csv min_samples_leaf {1,3,6,12,25,50,100,200,400,800}; model.joblib min_samples_leaf=25 | OK | |
| 216 | depth 4,6,8; chosen 6 | - | tuning.csv; CHOSEN max_depth 6 | OK | |
| 217 | learning rate 0.1 | 0.1 | xgboost_model.py:95 | OK | |
| 217 | min leaf weight 1,10; chosen 1 | - | tuning.csv; CHOSEN | OK | |
| 218 | share of stays and columns 0.8, 1; chosen 0.8 | - | xgboost_model.py:98-99 subsample = colsample_bytree | OK | |
| 219 | trees: every count 1 to 2,000; chosen 1,198 | 1,198 | tuning_curves.parquet trees 1..2000 (120,000 rows = 12 x 5 x 2000); mean-curve max for (6,1,0.8) at 1,198; cv_scores.csv trees 1198 | OK | |
| 228-229 | recal map fit on recalibration set | - | common.fit_recalibrators called on recal predictions in each notebook | OK | |
| 230-231 | Platt: two-parameter logistic on log-odds; leaves AUC unchanged | - | common.py LogisticRegression(C=inf) on clipped log-odds (slope + intercept); positive slopes (0.98, 0.99, 0.93); test_scores.csv raw AUC == Platt AUC for all 4 models | OK | |
| 232-233 | isotonic: non-decreasing step, ties move AUC slightly | - | IsotonicRegression(out_of_bounds="clip"); isotonic test AUC differs by 0.0002-0.0004 | OK | |
| 234-235 | one pooled map for every patient | - | fit_recalibrators has no group input | OK | |
| 241 | stratified 5-fold CV | 5 | common.FOLDS = StratifiedKFold(5, shuffle, seed 42) | OK | |
| 241-242 | same folds for every model | - | all notebooks use common.FOLDS on the same train | OK | |
| 243-244 | ten bins at deciles of predicted risk | 10 | comparison.py:103 calibration_curve(n_bins=10, strategy="quantile") | OK | code comment: fewer bins if risks tie (tree); OOF tree still gives 10 edges |
| 244-245 | CV results raw, mean +/- SD over five folds | - | common.cv_results (pandas std, ddof=1) on raw OOF | OK | |
| 246-247 | threshold = training base rate | 0.2306 | common.THRESHOLD = 0.2306; train 83,026/360,000 = 0.230628 | OK | Same as appendix caption l.485 |
| 251-252 | raw, Platt, isotonic scored on same 100,000 stays | 100,000 | comparison.py VERSIONS; test 100,000 | OK | |
| 254-256 | resample with replacement, same resample for all models, 1,000 times | 1,000 | comparison.py:72 N_BOOT = 1000; one_replicate uses one index for all models | OK | Rajkomar attribution not checkable here |
| 256-258 | 95% percentile intervals for AUC, Brier, diff from baseline; tie if CI includes 0 | 95% | comparison.py:73 LEVEL = 0.95; interval() np.percentile; *_tie columns in test_scores.csv | OK | |
| 258-259 | group stays resampled separately | - | one_replicate: rng.choice within each group's rows | OK | |
| 260-262 | both methods reported, Platt primary | - | comparison.py HEADLINE = "platt" | OK | |
| 263-265 | recommended = best test AUC unless simpler ties; order baseline, lasso, tree, XGBoost | - | comparison.py:305-316, MODELS order; pre-reg addendum | OK | |
| 266-268 | observed minus predicted rate | - | comparison.py group_scores_on: yb.mean() - risk.mean() | OK | |
| 269-270 | Medicaid - commercial (private + BCBS), Black - White | - | common.GROUPS; comparison.py CONTRASTS | OK | |
| 270-272 | Medicare, Other Race, group AUC/Brier context only | - | pre-reg addendum: group AUC/Brier exploratory | OK | |
| 273-274 | (i) baseline in CV without 3 diagnosis features | 3 | robustness_checks.py DIAGNOSIS_FEATURES (3), same common.FOLDS | OK | 14 features, 325 encoded columns on full train |
| 274-277 | (ii) baseline and XGBoost refit on 2023 train, recal on 2023 recal, scored on 2023 and 2024 test; change 2023->2024 | - | robustness_checks.py:168-205 (176,266 train / 19,542 recal stays); comparison.py:472-535 (test 48,767 / 51,233; statistic only_24 - only_23) | OK (incomplete) | Code drops discharge_year (16 features), which the paper does not say; pre-reg note says the paper would note settings were tuned with 2024 training stays included; not stated anywhere in draft |

### Results

| draft.tex line (or table file + row) | quoted claim (short) | paper value | source | status | notes |
|---|---|---|---|---|---|
| tab_results.tex, all rows | CV AUC/Brier mean ± SD; test AUC/Brier (95% CI) | see table | regenerated from cv_scores.csv + test_scores.csv (platt) | OK | Regenerated file is byte-identical to the committed one |
| tab_results Baseline | 0.7734±0.0017, 0.1447±0.0003, 0.7734 (0.7699, 0.7767), 0.1449 (0.1436, 0.1461) | — | baseline_logistic/cv_scores.csv; test_scores.csv Baseline/platt | OK | |
| tab_results Lasso | 0.7737±0.0017, 0.1446±0.0003, 0.7736 (0.7702, 0.7769), 0.1448 (0.1435, 0.1461) | — | penalized_logistic/cv_scores.csv; test_scores Lasso/platt | OK | |
| tab_results Tree | 0.7602±0.0012, 0.1465±0.0003, 0.7597 (0.7561, 0.7631), 0.1465 (0.1452, 0.1478) | — | decision_tree/cv_scores.csv; test_scores Tree/platt | OK | |
| tab_results XGBoost | 0.7900±0.0023, 0.1398±0.0006, 0.7893 (0.7860, 0.7925), 0.1403 (0.1389, 0.1416) | — | xgboost/cv_scores.csv; test_scores XGBoost/platt | OK | |
| 284 (caption tab:results) | "Cross-validated and test-set AUC and Brier score" | — | — | OK | Caption doesn't say ± is SD over folds, that intervals are 95% bootstrap, or that CV is raw and test is Platt (all stated in Setup, l.243–245, 252–254). Optional clarification |
| 293 | CV and test AUCs "agree to within 0.001" | 0.001 | check_results_numbers.py: \|diff\| = 0.00006, 0.00008, 0.00043, 0.00064 | OK | |
| 297 | XGBoost "0.016 AUC above the baseline" | 0.016 | test_scores XGBoost/platt auc_vs_baseline = 0.01596 (0.01458, 0.01724) | OK | |
| 297–298 | "no simpler model ties with it, so it is the recommended model (Fig. differences)" | — | comparison.ipynb output: XGB−Baseline +0.01596 (+0.01458,+0.01724), XGB−Lasso +0.01574 (+0.01440,+0.01703), XGB−Tree +0.02961 (+0.02732,+0.03171); "Recommended: XGBoost" | OK | Claim is true, but the cited figure shows only differences from the baseline. The XGB−Lasso and XGB−Tree intervals that decide the tie rule are in no table or figure (minor) |
| 299 | "The lasso's gain is negligible" | — | Lasso auc_vs_baseline +0.00023 (+0.00005, +0.00041), tie=False | OK | It's negligible in size, but its interval excludes zero, so by the paper's tie rule (l.255) it is not a tie. Readers who compare with Fig. differences (no visible bar at 0) may ask. Optional: "a negligible +0.0002" |
| 300 | "the tree ranks worse than the baseline" | — | Tree auc_vs_baseline −0.01365 (−0.01609, −0.01119) | OK | |
| 300–301 | Brier scores "follow the same order" | — | platt Brier: XGB 0.14026 < Lasso 0.14480 < Baseline 0.14486 < Tree 0.14652; AUC order XGB > Lasso > Baseline > Tree | OK | |
| 306 (caption fig:differences) | "test AUC and Brier score minus the baseline's" | — | fig_differences.pdf (streams identical to regenerated); points/intervals match test_scores *_vs_baseline | OK | |
| tab_calibration.tex Baseline | Raw 0.9, Platt 0.7, Isotonic 1.6 | — | cal_from_pdf.py: 0.869, 0.680, 1.643 | OK | Checked via the curves stored in fig_calibration.pdf, not regenerated (parquet missing) |
| tab_calibration.tex Lasso | 0.7, 0.6, 1.5 | — | 0.698, 0.613, 1.452 | OK | same caveat |
| tab_calibration.tex Tree | 2.6, 0.7, 0.6 | — | 2.592, 0.716, 0.570 | OK | same caveat |
| tab_calibration.tex XGBoost | 0.8, 0.7, 1.0 | — | 0.815, 0.706, 0.964 | OK | same caveat |
| 314–315 | Raw predictions of both logistic models and XGBoost "already calibrated" | — | raw max decile error 0.9 / 0.7 / 0.8 pp vs tree 2.6 | OK | Qualitative; supported |
| 315–317 | Platt brings every model "to within 0.7 percentage points of the observed rate in every decile" | 0.7 | Platt max errors 0.680, 0.613, **0.716**, **0.706** pp | ROUNDING | Tree (0.716) and XGBoost (0.706) are slightly over 0.7; the claim holds only after rounding to the table's 1 decimal |
| 318–319 | Isotonic "does no better, and for the logistic models does worse (Table calibration)" | — | Isotonic vs Platt max error: Baseline 1.6 vs 0.7, Lasso 1.5 vs 0.6, **Tree 0.6 vs 0.7**, **XGBoost 1.0 vs 0.7** | MISMATCH | The cited table shows isotonic doing *better* than Platt for the tree (0.570 vs 0.716) and *worse* for XGBoost (1.0 vs 0.7), not only for the logistic models. Brier (test_scores.csv): isotonic is slightly worse than Platt for every model (e.g. Tree 0.14660 vs 0.14652), so "no better" holds for Brier, but the sentence cites the table |
| 326–327 (caption tab:calibration) | "Largest test-set calibration error across risk deciles (percentage points)" | — | make_figures.write_calibration_table: max \|obs − pred\| ×100 over 10 quantile bins | OK | |
| 337 (caption fig:calibration) | "calibration curves for each model's raw, Platt, and isotonic predictions" | — | fig_calibration.pdf: 4 panels × 3 curves × 10 points | OK | Figure matches the caption and the table |
| 343–344 | XGBoost: "neither group contrast excludes zero" | — | fairness_contrasts.csv XGBoost/platt: includes_zero True, True | OK | |
| 346 | Black − White contrast "−0.01 points" | −0.01 | XGBoost/platt Black−White difference = −0.000139 → −0.014 pp | OK | |
| 347 | Medicaid − commercial "+0.6 points" | +0.6 | 0.00584 → +0.584 pp | OK | |
| 347–348 | interval "(−0.01 to +1.2)" "only just includes zero" | −0.01, +1.2 | low −0.0149 pp, high +1.217 pp | OK | Endpoints use different precision (2 dp vs 1 dp) on purpose so the low end doesn't show as 0.0; fine |
| 348–349 | "a small underprediction for Medicaid patients cannot be ruled out" | — | positive = Medicaid observed−predicted higher = underpredicted relative to commercial (Setup l.264–265) | OK | Direction correct ("relative to commercial" is implied) |
| 349 | "Both logistic models give the same result" | — | Baseline M−C +0.454 (−0.153, 1.114), B−W −0.022 (−0.632, 0.613); Lasso M−C +0.485 (−0.123, 1.136), B−W −0.044 (−0.655, 0.586); all include zero | OK | |
| 350–352 | Tree after Platt underpredicts Medicaid and Black relative to commercial and White "by 1.6 and 1.4 points" | 1.6, 1.4 | Tree/platt M−C +1.584 (0.949, 2.215); B−W +1.381 (0.750, 2.021); includes_zero False | OK | Sign and direction correct |
| 352–353 | pooled recalibration "fixed its overall calibration (Table calibration)" | — | Tree raw 2.6 → Platt 0.7 | OK | |
| 358 (caption fig:fairness) | "difference in observed − predicted between payer and race groups" | — | fig_fairness.pdf (streams identical to regenerated); points match fairness_contrasts platt | OK | Caption doesn't say the bars are 95% bootstrap intervals or that the predictions are Platt (the panel title says Platt). Optional |
| 368–369 | baseline CV AUC "drops from 0.773 to 0.648" | 0.773, 0.648 | baseline_logistic cv mean 0.7734; diagnosis_ablation cv mean 0.6476 | OK | |
| 369 | Brier "(0.169)" | 0.169 | ablation cv brier mean 0.16862 | OK | |
| 369–370 | "barely beats the 0.177 of predicting the base rate" | 0.177 | p(1−p) with training base rate 0.2306 (appendix l.485) = 0.1774 | OK | Base rate is from the paper's appendix; robustness notebook doesn't save a no-skill Brier, so this is recomputed, not read from a file |
| 374–375 | XGBoost (2023-trained) "AUC falls from 0.786 to 0.779" | 0.786, 0.779 | year_check.csv XGBoost/platt/auc: 0.785788 → 0.779262 | OK | |
| 375–376 | "a drop whose interval only just excludes zero" | — | vs_2023 −0.00653 (−0.01289, −0.0000184) | OK | |
| 378 | baseline "from 0.772 to 0.768" | 0.772, 0.768 | 0.771832 → 0.767794 | OK | |
| 378–379 | baseline "within noise (its interval includes zero)" | — | vs_2023 −0.00404 (−0.01058, +0.00276) | OK | |
| 379–381 | "Neither model's Brier score or overall calibration changes detectably" | — | Brier vs_2023: Baseline (−0.00100, +0.00441), XGB (−0.00073, +0.00457); gap: Baseline (−0.73, +0.25) pp, XGB (−0.70, +0.29) pp; all include zero | OK | The vs_full intervals in year_check.csv exclude zero, but the paper uses the vs_2023 statistic as defined in Setup l.277 |
| 390 (caption fig:year) | "Models trained on 2023 stays only: change from 2023 to 2024 test stays" | — | fig_year_check.pdf (streams identical to regenerated); points match vs_2023 platt | OK | |
| Cross-section: abstract l.61–62 | "AUC 0.789, 95% interval 0.786–0.793; 0.016 above" | — | 0.78933 (0.78600, 0.79255); +0.01596 | OK | Consistent with the Results |
| Cross-section: abstract l.64–66 | +0.6 (−0.01 to +1.2); −0.01 (−0.6 to +0.6) | — | +0.584 (−0.015, 1.217); −0.014 (−0.605, 0.598) | OK | |
| Cross-section: abstract l.69, discussion l.403 | tree "1.4–1.6 points" | — | 1.381, 1.584 | OK | |
| Cross-section: abstract l.75 | XGBoost "loses under 0.01 AUC" | — | −0.0065 | OK | |
| Cross-section: abstract l.76–77, l.410 | 0.773 → 0.648 | — | as above | OK | |
| Cross-section: l.416–417 | intervals rule out > "about 1.2 points for payer and 0.6 for race" | — | XGB M−C high 1.217; B−W (−0.605, 0.598) | OK | |

### Discussion and appendix

| draft.tex line (or table file + row) | quoted claim (short) | paper value | source | status | notes |
|---|---|---|---|---|---|
| 396-398 | no evidence XGBoost calibrated differently, Medicaid vs commercial / Black vs White | both contrasts include 0 | fairness_contrasts.csv, XGBoost platt: Med-Com +0.584 (-0.015, +1.217), B-W -0.014 (-0.605, +0.598), includes_zero True for both | OK | |
| 399-401 | hospital "would therefore not meaningfully under-plan for Medicaid or Black patients" | (verbal) | Medicaid gap +0.24 (-0.15, +0.63); contrast upper bound +1.22 | OK | Interpretive. It is a little stronger than Results L347-349 ("a small underprediction for Medicaid patients cannot be ruled out"). It is defensible because the intervals cap it near 1 point, but see the optional suggestion below. |
| 401 | "the pruned tree" | ccp_alpha > 0 | docs/notes/2026-11-13-decision-tree-changes.md: chosen ccp_alpha = 1e-5 | OK | |
| 402 | "similar overall calibration after Platt scaling" | (verbal) | tab_calibration.tex Platt column: Tree 0.7, Baseline 0.7, Lasso 0.6, XGBoost 0.7 | OK | |
| 402-404 | tree underpredicts Medicaid and Black "by 1.4--1.6 points" | 1.4-1.6 | fairness_contrasts.csv, Decision tree platt: Med-Com +1.584 (+0.949, +2.215), B-W +1.381 (+0.750, +2.021) | OK | Matches Results L351 ("1.6 and 1.4") and Abstract L69. The direction is right: positive means underpredicted. |
| 409-411 | admission-day AUC "between 0.648 (no diagnosis) and 0.773 (the final diagnosis)" | 0.648 / 0.773 | diagnosis_ablation/cv_scores.csv auc mean 0.64761; baseline_logistic/cv_scores.csv auc mean 0.77343 | OK | These are CV means. The "between" bound is an argument, not a computed result: a noisy working diagnosis is assumed to do no worse than no diagnosis. Consistent with L76-77 and L368-369. |
| 412-415 | one pooled recalibration map; "as the tree shows"; group-specific map not tested | (verbal) | common.recalibrate applies one Platt/isotonic map per model; the tree's contrasts exclude 0 after Platt | OK | |
| 416-418 | XGBoost intervals rule out contrasts larger than "about 1.2 points for payer and 0.6 points for race" | 1.2 / 0.6 | XGBoost platt: payer upper +1.217; race (-0.605, +0.598) | OK | The payer interval is one-sided in practice: the lower end is -0.015, so the 1.2 applies only to Medicaid underprediction. The wording "larger than" is still true. |
| 419-422 | no patient identifier; "Other Race" pools dissimilar groups; one random sample of 2023-24 NY stays | (verbal) | Data section L138-140; common.draw_sample | OK | |
| 458-464 fig_fairness_all caption | "Platt-recalibrated ... by payer (top) and by race (bottom)" | | make_figures.plot_fairness_all: rows = FEATURES [payer, race], HEADLINE = platt; image checked | OK | |
| 458-464 fig_fairness_all caption | "ten bins at the deciles of predicted risk within each group" | 10 | check_numbers.py: tree Platt payer curves (Medicaid, Commercial, Medicare) have **9** bins because tied tree risks merge quantile edges; every other model/group panel has 10 | MISMATCH (minor) | The figure itself shows 9 points on the tree payer curves. comparison.py already says "fewer if risks tie, as for the tree". |
| 458-464 fig_fairness_all caption | "the dotted line is perfect calibration" | | square_calibration_axes: linestyle ":" | OK | |
| 466-470 tab_groups caption | "Every group on the test set" | | common.GROUPS: payer has Medicaid/Commercial/Medicare = 95,425 of 100,000 test stays; race has White/Black/Other Race = 98,754. Not shown: Self-Pay 1,304; Managed Care, Unspecified 1,168; Federal/State/Local/VA 1,027; Miscellaneous/Other 981; Dept. of Corrections 93; Unknown 2; Multi-racial 1,246 | MISMATCH (wording) | Data section L139 says race "has four categories", but the table shows three. |
| 466-470 tab_groups caption | observed - predicted "in percentage points" with "95% bootstrap interval"; AUC/Brier context only | | write_group_table scale=100; comparison.py LEVEL=0.95, groups resampled separately (Methods L257-258) | OK | |
| tab_groups.tex, Stays column (all models) | 27,632 / 18,932 / 48,861 / 52,193 / 19,851 / 26,710 | | fairness_by_group.csv stays; recomputed from test labels identically | OK | |
| tab_groups.tex, Observed column | .213 / .158 / .272 / .225 / .266 / .216 | | recomputed: 0.2130, 0.1577, 0.2723, 0.2252, 0.2657, 0.2159 | OK | These are test-set rates. Intro L102-104 quotes cohort rates (21.2, 16.0, 26.7, 22.5%), which is intentional per docs/notes/2026-12-02-group-base-rates.md and agrees within 0.3 points. |
| tab_groups.tex, Predicted column (Baseline/Lasso/Tree) | e.g. Tree Black .256, Tree Commercial .169 | | recomputed from model.joblib + recalibrators: Tree Black 0.2556, Tree Comm 0.1688, Baseline Medicaid 0.2114, Lasso Medicaid 0.2111, ... all equal to saved | OK | XGBoost predicted values can only be checked against the CSV, because results/xgboost/model.joblib and recal_predictions.parquet are absent. |
| tab_groups.tex, Obs - pred column, all 24 rows | e.g. Tree Medicaid +0.48 (+0.08, +0.90), Tree Commercial -1.11 (-1.56, -0.65), XGB Medicaid +0.24 (-0.15, +0.63) | | fairness_by_group.csv gap, gap_low, gap_high x 100; observed - predicted - gap = 0 exactly; regenerated table byte-identical | OK | The group gaps difference to the saved contrasts exactly (Tree 0.48 - (-1.11) = 1.58; XGB +0.01 - (+0.02) = -0.01 after rounding). |
| tab_groups.tex, AUC/Brier columns | | | fairness_by_group.csv exploratory_auc / exploratory_brier; regenerated byte-identical | OK | |
| 482-486 tab_threshold caption | threshold "equal to the training base rate (0.2306)" | 0.2306 | common.THRESHOLD = 0.2306; recomputed train y mean = 0.230628 (360,000 stays); flag rule risk >= THRESHOLD | OK | |
| 482-486 tab_threshold caption | "Platt-recalibrated", "test-set" | | test_scores.csv rows version == platt | OK | |
| tab_threshold.tex Baseline | 0.406 / 0.704 | | test_scores.csv platt 0.40642 / 0.70390; recomputed identically | OK | |
| tab_threshold.tex Lasso | 0.407 / 0.704 | | 0.40654 / 0.70364; recomputed identically | OK | |
| tab_threshold.tex Tree | 0.407 / 0.659 | | 0.40663 / 0.65863; recomputed identically | OK | |
| tab_threshold.tex XGBoost | 0.421 / 0.710 | | 0.42138 / 0.70997 (CSV only, no saved model) | OK | |
| 246-247 (cross-ref) | precision/recall "for context only" at the training base rate | | consistent with the appendix | OK | |
