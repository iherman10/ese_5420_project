# Presentation outline (5 minutes)

10 slides: a title slide, 8 content slides at about 35 s each, and a closing slide. The style follows the STAT 5900 deck: a heading, 2–3 short bullets, and at most one plain chart with a caption title.

Slide charts are made by `make_slide_figures.py` and written to `slide_figures/`. They are slide-size versions of the paper's figures, in plain matplotlib with 14–16 pt fonts.

## 1. Title

- Predicting Long Hospital Stays, and Whether the Risks Hold for Every Group
- Isaac Herman · ESE 5420 · Dec 2026

## 2. Why predict long stays? (context)

- Hospitals plan beds around patients who will stay a long time. Here, a long stay is more than 7 days, the same cutoff Rajkomar et al. (2018) used.
- Long stays are 23% of unplanned admissions but use 61% of all bed-days.
- Planning needs predicted probabilities that are right (calibrated), not just a good ranking.

**Chart:** "Length of Stay, Unplanned NY Admissions 2023–24". A histogram of days 1–30, plus one bar for 31+, as a share of stays. A dashed line falls between days 7 and 8, and the bars at 8 days and above are shaded as long (`los_histogram.png`).

*Say:* Most stays are short, with a mode of 2 days and a median of 4, but the tail past a week takes most of the beds.

## 3. Data and cohort (context)

- NY SPARCS inpatient discharges, 2023–24: 4.32M stays. Keeping unplanned admissions (emergency, urgent or trauma) leaves 3.19M.
- Only information known at admission is used, 17 features in all. Charges, severity and DRG are left out because they reveal the outcome.
- Base rates differ by group: Medicaid 21% vs. commercial 16%, and Black 27% vs. White 22.5%.

**Chart:** "Long-Stay Rate by Group". A horizontal bar chart of six groups: Medicaid, Commercial and Medicare, then White, Black and Other Race. A reference line marks the overall rate, 23.1% (`group_rates.png`).

*Say:* Because base rates differ, I judge fairness by calibration within each group rather than by equal error rates.

## 4. Method: four models, one protocol

- The models are a logistic regression baseline, lasso, a pruned decision tree and XGBoost. All four use the same features, folds and test set.
- The 500k sample is split into train (360k, tuned by 5-fold CV), recalibration (40k, Platt scaling) and test (100k, used once).
- Differences between models come with paired bootstrap 95% intervals. An interval that includes 0 counts as a tie.

**Chart:** none, or a simple bar split 72 / 8 / 20.

*Say:* I fixed the statistics before opening the test set.

## 5. XGBoost ranks stays best

- XGBoost has a test AUC of 0.789, 0.016 above the baseline's 0.773.
- The lasso's gain is tiny (about 0.0002), and the tree is lower at 0.760.
- CV and test AUC agree to within 0.001.

**Chart:** "Test AUC by Model". Each model's AUC as a dot with its 95% interval (`test_auc.png`). The axis starts at 0.75, so it uses dots rather than bars.

*Say:* XGBoost is the pick, though the gain over plain logistic regression is modest.

## 6. Overall calibration: Platt fixes every model

- The tree's raw predictions were off by as much as 2.6 points.
- After Platt scaling, every decile of every model is within 0.7 points of the observed rate.
- On average, all four models now look equally well calibrated.

**Chart:** "Calibration Error Before and After Platt Scaling" (`calibration.png`). Two panels, the tree and XGBoost. Each shows observed − predicted for every risk decile, raw vs. Platt. Plain calibration curves sit too close to the diagonal for a 2-point error to show.

*Say:* So far the models look equally good, but that changes when we look within groups.

## 7. Calibration by group: XGBoost passes, the tree doesn't (key slide, about 60 s)

- XGBoost's calibration gaps are small for both pairs. Medicaid − commercial is +0.6 points (−0.01 to +1.2), and Black − White is 0.0 points (−0.6 to +0.6). Both intervals include zero.
- The tree underpredicts long stays for Medicaid patients by 1.6 points and for Black patients by 1.4 points, even though its overall calibration matched XGBoost's.
- A single recalibration map can't fix gaps that differ by group.

**Chart:** "Calibration Gap Between Groups". A slide version of `fig_fairness` with larger text. XGBoost and the tree are highlighted, and the baseline and lasso are greyed out (`fairness.png`).

*Say:* Good overall calibration doesn't guarantee calibration within each group, so you have to check.

## 8. Robustness checks

- Diagnosis is coded at discharge. Without it, AUC falls from 0.773 to 0.648, so a true admission-day model lands between the two.
- Over time: trained on 2023 only, XGBoost's AUC goes from 0.786 on 2023 to 0.779 on 2024, and its calibration holds.

**Chart:** "AUC With and Without Diagnosis". Two bars (`diagnosis.png`). The year check can be stated in text alone.

*Say:* Most of the signal comes from the diagnosis, and drift over one year is small.

## 9. Takeaways and limitations

- XGBoost is the best model: AUC 0.789, with no detectable calibration gap by payer or race.
- Check calibration within groups, not just overall.
- Limitations:
  - The diagnosis is coded at discharge.
  - The study can't rule out gaps smaller than about 1.2 points (payer) or 0.6 points (race).
  - The data is New York only, with no patient IDs.

**Chart:** none.

## 10. Thank you

## Notes for review

- The bed-days share on slide 2 (60.8%) is new and is not in the paper. The script prints it, counting stays recorded as "120+" as 120 days.
- On slide 5, say "tiny" for the lasso, not "tied": its interval narrowly excludes zero.
- On slide 7, XGBoost's payer interval only just includes zero (its lower end is −0.0001).
- To cut time, merge slide 4 into slide 3, or drop slide 6 and say its one line at the start of slide 7.
