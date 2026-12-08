# Citation checks for the final draft
Created: 2026-12-08
Scope: Every citation in `analysis/paper/final_draft/draft.tex`: whether each source exists with the metadata in `references.bib`, whether the passage it is cited for actually says what the paper says, and whether the reference list holds only works cited in the text. Line numbers refer to `draft.tex` as of commit d298ddc (the unedited copy of the third draft). The checks changed nothing in the paper; the Outcome column records which fixes were applied afterwards on the `final-edits` branch.

## How the check was done

- Four subagents took two cited works each (`sparcs` + `kleinberg2017`, `rajkomar2018` + `hautz2019`, `jain2024` + `stone2022`, `zeleke2023` + `wang2024`). Each checked the bib entry against the DOI/Crossref/Europe PMC/publisher record, read the full text (PMC, Europe PMC XML, publisher PDF, arXiv, or the Health Data NY dataset documents), and for every citing sentence recorded the claim, the supporting passage verbatim, and where to find it.
- Verdicts: SUPPORTED (the source says this), PARTIAL (supports part; the rest is overstated), NOT SUPPORTED, COULD NOT ACCESS. Quotes below are copied from the sources, not paraphrased.
- To check an entry yourself: open the link, go to the named section/page, and search for a few words of the quote.

## Summary

- **All 8 cited works exist, and all 8 bib entries are accurate** (authors and order, title, venue, volume/article, year, DOI).
- **10 citing passages: 9 SUPPORTED, 1 PARTIAL (Hautz, l.114–116), 0 NOT SUPPORTED.** No invented claims or quotes were found.
- **Reference list: clean.** The rendered `draft.pdf` lists exactly the 8 works cited in the text (Hautz, Jain, Kleinberg, NYSDOH SPARCS, Rajkomar, Stone, Wang, Zeleke). There is no `\nocite`. `references.bib` also holds 11 entries the text never cites (reilly2018, ramadan2025, kapoor2023, platt1999, zadrozny2002, niculescu2005, chouldechova2017, obermeyer2019, chen2016, probst2019, pedregosa2011); BibTeX leaves them out of the PDF, so they need no action, but they can be deleted from the `.bib` for tidiness.

### Items to fix or consider

| # | Line | Key | Verdict | Problem | Suggested fix | Outcome (2026-12-08) |
|---|---|---|---|---|---|---|
| 1 | 114–116 | hautz2019 | PARTIAL | "about one in eight emergency patients": the 12.3% is right, but the study covers only adults admitted from the ER to internal-medicine wards at one Swiss hospital, and its authors say it "cannot be generalized to the whole ER population". | "…for about one in eight (12.3\%) patients admitted to internal medicine through the emergency department \citep{hautz2019}…" | **Applied**, without "(12.3\%)" to keep the line count: "…for about one in eight patients admitted to internal medicine through the emergency department \citep{hautz2019}…" |
| 2 | 111–113 | jain2024 | SUPPORTED (wording) | "earlier work on the same data": Jain used SPARCS 2016, not 2023–24; and Jain itself calls its inputs "variables collected at the time of admission" (that disposition/APR codes are discharge fields is our reading). | "…which earlier work on SPARCS data used, such as patient disposition and APR DRG and severity codes \citep{jain2024}…" | **Applied**, first part only: "which earlier work on SPARCS data used". The excluded fields are already listed in the Data section. |
| 3 | 181–183 | zeleke2023 | SUPPORTED (wording) | The sentence calls our baseline "unpenalized", then cites Zeleke's logistic regression, which used scikit-learn defaults (L2, C = 1), so it was probably lightly penalized. One single-hospital study for "has been shown". | "…which can compete with higher-capacity models: in one emergency-department study using triage information, logistic regression came within 0.002 AUC of gradient boosting (0.752 vs 0.754) \citep{zeleke2023}." | **Applied** as suggested. |
| 4 | 99–104 | kleinberg2017 | SUPPORTED (wording) | The theorem has a second exception, perfect prediction. | "…because, except when prediction is perfect, the two cannot both hold when groups' base rates differ…" | Not applied. |
| 5 | 141–143 | sparcs | SUPPORTED (wording) | The publisher lists facilities "that … have the majority of their discharges related to rehabilitation or life-support", not facilities of that type. | "…stays at facilities the publisher lists as having mostly rehabilitation or life-support discharges…" | **Applied** as suggested. |
| 6 | 95–97 | wang2024 | SUPPORTED (wording) | Wang compares low-income with "other-income" patients (top three zip-code income quartiles), and its "calibration" is mainly the Brier score, not within-group calibration curves. | Optional: "…for patients outside than inside the lowest zip-code income quartile \citep{wang2024}." | Skipped: "higher- than lower-income" is a fair shorthand. |
| 7 | 146–148 | sparcs (uncited) | — | "8 days or more, that is, discharge at least seven days after admission" is correct, but it rests on the SPARCS dictionary's LOS definition, which isn't cited there. | Optional: "SPARCS records length of stay as discharge date minus admission date plus one \citep{sparcs}". | Skipped: not important enough. |

## Bibliography entries

| Key | Checked against | Result |
|---|---|---|
| sparcs | Dataset pages https://health.data.ny.gov/d/46xm-urtu (2023) and https://health.data.ny.gov/d/sf4k-39ay (2024), their metadata API, overviews and data dictionaries | Accurate: titles "Hospital Inpatient Discharges (SPARCS De-Identified): 2023" / "…: 2024"; publisher NYSDOH; 2025 (2023 documents dated June 2025, 2024 documents October 2025). |
| kleinberg2017 | https://doi.org/10.4230/LIPIcs.ITCS.2017.43 (landing page and PDF); arXiv 1609.05807 | Accurate: ITCS 2017, LIPIcs vol. 67, pp. 43:1–43:23. Optional: add editor Christos H. Papadimitriou. |
| rajkomar2018 | Europe PMC (PMC6550175); https://www.nature.com/articles/s41746-018-0029-1 | Accurate: all 35 authors in order; npj Digital Medicine 1:18, 2018. |
| hautz2019 | Europe PMC (PMC6505221) | Accurate: all 10 authors in order; Scand J Trauma Resusc Emerg Med 27(1):54, 2019. |
| jain2024 | Crossref; Europe PMC (PMC11288104) | Accurate: BMC Health Services Research 24(1):860, 2024. |
| stone2022 | Crossref; PLOS JATS XML | Accurate: PLOS Digital Health 1(4):e0000017, 2022 (Dukyong Yoon is the editor, not an author). |
| zeleke2023 | Europe PMC (PMC10426288); Frontiers PDF | Accurate: Frontiers in AI 6:1179226, 2023. |
| wang2024 | Europe PMC (PMC11066744) | Accurate: JMIR 26:e47125, 2024. |

## Every citing passage, in paper order

### 1. Lines 86–88: `stone2022`, `jain2024`, `zeleke2023`

> "Length of stay (LOS) drives how a hospital uses its beds and staff and what a stay costs, so LOS prediction has been proposed for capacity planning and resource allocation \citep{stone2022,jain2024,zeleke2023}."

**Claim:** LOS matters for beds, staff and cost; LOS prediction has been proposed for capacity planning and resource allocation. **Verdict: SUPPORTED** (together the three cover every part; Stone covers beds/staff/allocation, Jain capacity planning/cost, Zeleke resources/cost).

- **Stone 2022** — https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000017 (PDF: https://journals.plos.org/digitalhealth/article/file?id=10.1371/journal.pdig.0000017&type=printable)
  - Abstract, PDF p. 1: "Hospital length of stay of patients is a crucial factor for the effective planning and management of hospital resources. There is considerable interest in predicting the LoS of patients in order to improve patient care, control hospital costs and increase service efficiency."
  - Author summary, p. 2: "LoS has long been used as a measure for hospitals so that they can better improve patient care, reduce overall costs, and appropriately allocate resources according to staff and patient needs."
  - Section 1 "Hospital length of stay", para 1, p. 2: "Several approaches have been developed to predict admissions, patient bed needs and overall bed utilisation for healthcare systems."
  - Section 6 "Shortcomings of current LoS research", p. 27: "this information can be used to improve the future allocation of resources."
- **Jain 2024** — https://pmc.ncbi.nlm.nih.gov/articles/PMC11288104/ (no PDF page numbers; locations by section)
  - Abstract, Background: "…length of stay (LoS) in a hospital, which is crucial in estimating healthcare costs and planning hospital capacity for future needs."
  - Introduction, para 7: "The success of our model will be beneficial to healthcare providers and policymakers for capacity planning purposes and to understand how to control healthcare costs."
- **Zeleke 2023** — https://pmc.ncbi.nlm.nih.gov/articles/PMC10426288/ (PDF: https://www.frontiersin.org/articles/10.3389/frai.2023.1179226/pdf)
  - Section 1.1, para 1, PDF p. 2: "Accurate LoS prediction enables the efficient use of medical resources, better clinical decision-making, and provision of useful prognostic information."
  - Same paragraph: "In hospital management, LoS is critical in determining hospital costs and patient satisfaction."

### 2. Lines 95–97: `wang2024`

> "In an audit of hospital readmission models on statewide discharge data, calibration was better for White than for Black patients and for higher- than for lower-income patients \citep{wang2024}."

**Verdict: SUPPORTED.** Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC11066744/ (locations by section; the JMIR PDF blocks scripts).

- Results, "Predictive Performance", last paragraph before Table 3: "Calibration was better in the White (compared to the Black) population and other-income (compared to low-income) populations in both states, and the AUC was higher or similar in the Black (compared to the White) population." (The abstract's Results says nearly the same.)
- Methods, "Study Population and Data" (statewide data): "This retrospective study included 1.9 million adult inpatient discharges in Maryland and 8.7 million inpatient discharges in Florida from 2016 to 2019. The State Inpatient Databases (SIDs) … were used for this analysis."
- Nuances: "other-income" = the top three quartiles of zip-code median income ("The low-income group was defined as the fourth quartile of the median state household income, whereas the remaining 3 quartiles were grouped as other income", Methods, "Measures"); calibration was judged by "area under the curve (AUC), Brier statistic, and Hosmer-Lemeshow goodness of fit" (same section).

### 3. Lines 99–104: `kleinberg2017`

> "We therefore judge fairness by calibration within groups rather than by equal error rates, because the two cannot both hold when groups' base rates differ \citep{kleinberg2017}, as they do here: …"

**Verdict: SUPPORTED** (optional fix #4). Source: https://drops.dagstuhl.de/storage/00lipics/lipics-vol067-itcs2017/LIPIcs.ITCS.2017.43/LIPIcs.ITCS.2017.43.pdf (also arXiv 1609.05807). The percentages in the rest of the sentence are ours, not the source's.

- Theorem 1, p. 43:6: "Consider an instance of the problem in which there is a risk assignment satisfying fairness conditions (A), (B), and (C). Then the instance must either allow for perfect prediction (with pσ equal to 0 or 1 for all σ) or have equal base rates." Condition (A) is "Calibration within groups" (p. 43:5).
- Section 1, p. 43:3, linking (B) and (C) to error rates: "These balance conditions can be viewed as generalizations of the notions that both groups should have equal false negative and false positive rates."

### 4. Lines 111–113: `jain2024`

> "A model meant for planning may only use what is known at admission, so we exclude fields filled in at discharge, which earlier work on the same data used \citep{jain2024}, with one exception: …"

**Verdict: SUPPORTED** (optional fix #2). Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC11288104/

- Results, "Feature importance, selection and feature engineering", para 2: "We find that the features, "APR DRG Code", "APR Severity of Illness Code", "Patient Disposition", "CCS Procedure Code", are very useful in predicting the LoS."
- Discussion, para 2 (Fig. 22): "the features of "APR DRG Code", "APR Severity of Illness Code" and "Patient Disposition" are the most important top-level features to predict the LoS."
- Methods, "Data pre-processing and cleaning", para 3 (they removed only costs/charges): "The column 'Total Costs' (and in a similar way, 'Total Charges') are usually proportional to the LoS, and it would not be fair to use these variables to predict the LoS. Hence, we removed this column."
- Caveats: Methods, "Brief description of the dataset": "The data we accessed was from the year 2016"; Introduction, para 7: "…whether we can predict the patient LoS from variables collected at the time of admission."

### 5. Lines 114–116: `hautz2019`

> "…we keep the principal diagnosis as a stand-in for the working diagnosis at admission. The two differ substantially for about one in eight emergency patients \citep{hautz2019}, …"

**Verdict: PARTIAL** (fix #1). Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC6505221/

- Abstract, Results: "The discharge diagnosis differed substantially from the admittance diagnosis in 12.3% of cases." (12.3% ≈ 1 in 8.1; "differed substantially" is the source's wording.)
- Results, "Relation of change in diagnosis to critical outcomes", first sentence: "A diagnostic discrepancy was identified in 93 (12.3%) of the patients included (Fig. 1 and Table 3)."
- Population, Methods, "Study procedure": "All patients of 18 years or older hospitalized from the emergency room (ER) to any internal medicine (IM) ward were included".
- Why PARTIAL, Discussion, limitations (end): "our study only included patients admitted to the IM, a group that was generally triaged as more urgent than the overall ER population. Therefore, our results cannot be generalized to the whole ER population."
- Note: the source's own Conclusion says "every ninth patient", which disagrees with its 12.3%; the draft follows the reported 12.3%.

### 6. Lines 136–140: `sparcs`

> "We use the NYSDOH SPARCS \emph{Hospital Inpatient Discharges (De-Identified)} files for 2023 and 2024 \citep{sparcs}, 4{,}322{,}491 stays in all. Each row is one stay; there is no patient identifier, age is given in five bands, ZIP code is cut to three digits, and race has four categories, with ``Other Race'' including Native American and Asian/Pacific Islander patients."

**Verdict: SUPPORTED.** 2024 Data Dictionary: https://health.data.ny.gov/api/views/sf4k-39ay/files/a768e7f9-db7a-42ce-bedc-e2c88186c687 (the 2023 dictionary, https://health.data.ny.gov/api/views/46xm-urtu/files/cf754ac6-e5d5-47f2-88aa-e91a741a4ea0, says the same).

- 4,322,491 stays: the row counts on the two dataset pages, 2,125,754 (2023) + 2,196,737 (2024).
- One row per stay: dataset page, About: "Granularity: Discharge".
- No patient identifier: no ID field in the dictionary's field list (pp. 2–3); dataset description: "The health information is not individually identifiable; all data elements considered identifiable have been redacted."
- Age, dictionary p. 2, "Age Group": "Grouped into the following age groups: 0 to 17, 18 to 29, 30 to 49, 50 to 69, and 70 or Older."
- ZIP, dictionary p. 2, "Zip Code - 3 digits": "The first three digits of the patient's zip code."
- Race, dictionary p. 2, "Race": "Black/African American, Multi-racial, Other Race, White. Other Race includes Native Americans and Asian/Pacific Islander."

### 7. Lines 141–143: `sparcs`

> "We keep emergency, urgent, and trauma admissions and drop newborns, records whose facility was blanked for confidentiality, and stays at facilities the publisher lists as rehabilitation or life-support facilities \citep{sparcs}."

**Verdict: SUPPORTED** (optional fix #5). 2024 Overview: https://health.data.ny.gov/api/views/sf4k-39ay/files/4569ea58-f227-4251-8d10-869f070c0444 (2023 Overview: https://health.data.ny.gov/api/views/46xm-urtu/files/c1844a97-cb39-4f72-80fd-6d24bab9f931, identical list).

- Overview, "Limitations of Use", p. 4 of 5: "The de-identified data file contains facilities that while Article 28 certified have the majority of their discharges related to rehabilitation or life-support. These facilities are listed below." The 10 facility IDs listed (000340, 000775, 000831, 000968, 001046, 001138, 001460, 001486, 009431, 010223) match `SPECIALTY_FACILITIES` in `analysis/common.py`.
- Dictionary p. 2, "Type of Admission": "Elective, Emergency, Newborn, Not Available, Trauma, Urgent."
- Dictionary p. 2, "Facility Name": "For records with enhanced de-identification, 'Redacted for Confidentiality' is noted."

### 8. Lines 146–148: `rajkomar2018` (and the SPARCS LOS definition)

> "The outcome is $y = 1$ when the recorded length of stay is 8 days or more, that is, discharge at least seven days after admission, matching \citet{rajkomar2018}; 23.1\% of stays are long."

**Verdict: SUPPORTED.** Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC6550175/

- Rajkomar, Methods > "Outcomes" > "Long length of stay": "We predicted a length of stay at least 7 days, which was approximately the 75th percentile of hospital stays for most services across the datasets. The length of stay was defined as the time between hospital admission and discharge."
- Why "8 or more" means "at least seven days after admission": 2024 Data Dictionary p. 2 (link in passage 6), "Length of Stay": "The total number of patient days at an acute level and/or other than acute care level (excluding leave of absence days) (Discharge Date - Admission Date) + 1. Length of Stay greater than or equal to 120 days has been aggregated to 120+ days." The 2023 dictionary has the same wording. Neither year has an LOS of 0; the minimum is 1. (Exact except for stays with leave-of-absence days, which is negligible.)
- The 23.1% is our cohort's rate (Rajkomar's was 23.9%).

### 9. Lines 181–183: `zeleke2023`

> "The baseline is unpenalized logistic regression, which has been shown to compete with higher-capacity models: on triage data it came within 0.002 AUC of gradient boosting \citep{zeleke2023}."

**Verdict: SUPPORTED** (optional fix #3). Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC10426288/ (PDF pages from https://www.frontiersin.org/articles/10.3389/frai.2023.1179226/pdf)

- Abstract, Results, PDF p. 1: "The GB classifier best predicted PloS (accuracy 75%, AUC 75.4%, Brier score 0.181), followed by LoR classifier (accuracy 75%, AUC 75.2%, Brier score 0.182)."
- Section 3.3 and Table 4, PDF pp. 10–11: "GB was the best-performing classifier, followed by LoR (AUC = 0.752)…"; Table 4 gives GB 0.754, LoR 0.752 (difference 0.002, exact).
- Triage data, Section 2.1.2 "Independent variables", p. 4: "Any information collected at triage and available from ED admissions was considered as a predictor of LoS or PLoS."
- Penalty caveat, Table 2, p. 6, LoR row: "No critical hyperparameters need to be tuned."; Section 2.2.1.6: "Python sklearn.LogisticRegression package was used for this classifier." (scikit-learn's default is L2 with C = 1.)

### 10. Lines 254–256: `rajkomar2018`

> "We resample the test stays with replacement, score every model on the same resample, and repeat 1{,}000 times, as \citet{rajkomar2018} do."

**Verdict: SUPPORTED.** Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC6550175/

- Methods > "Model evaluation and statistical analysis", para 1: "Model accuracy is reported on the test set, and 1000 bootstrapped samples were used to calculate 95% confidence intervals."
- Rajkomar does not say the resamples were shared across models or that percentile intervals were used; the sentence credits only the 1,000-resample step, which is fine. Don't extend the attribution.
