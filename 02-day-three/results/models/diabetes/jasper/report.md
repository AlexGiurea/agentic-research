# Readmission within 30 days: report

## What was built
- **Question answered:** for a patient going home from a hospital stay, the chance they are back in hospital within 30 days (the data's `readmitted` value `<30`).
- **Method:** gradient-boosted decision trees (LightGBM), 660 trees, trained on the 71,995 stays in the file that are usable. Stays where the patient died in hospital (discharge codes 11, 19, 20, 21) are left out, because none of them were readmitted. Patients are counted once per stay, and the same patient never appears in both training and testing.
- **Inputs:** only fields known at discharge: age, gender, race, weight, insurance, admission type and source, discharge destination, days in hospital, lab and other procedure counts, number of medicines and diagnoses, admitting specialty, first three diagnosis codes, prior-year visits, glucose and HbA1c results, and each diabetes medicine (and whether it was changed). Patient and encounter IDs are not used.
- **Files:**
  - `predict.py`: `python3 predict.py new_patients.csv out.csv` writes `p_back_30d`, one row per stay. It runs on one core in about 1.5 seconds for 3,000 stays.
  - `model.txt`, `categories.json`: the saved model used by `predict.py`.
  - `index.html`: the page to type in one patient. Open it in any web browser. It needs `model_data.js` and `scorer.js` in the same folder, and works offline.
  - `train.py`, `make_page_model.py`: rebuild the model and page files.
  - `holdout_metrics.json`, `calibration_holdout.csv`: the test results below.

## How good it is
Test: 20% of patients (14,368 stays) held out from training, never seen by the model.

| Measure | Result |
|---|---|
| AUC (ranks a readmitted patient above a non-readmitted one) | 0.68 |
| AUC, 5-fold check across patients (mean, spread) | 0.676 (0.005) |
| Accuracy at a 50% cut-off | 0.89 |
| Accuracy of always answering "no readmission" | 0.89 |
| Share of all readmissions among the 10% of patients with the highest predicted risk | 23% |
| Share of all readmissions among the 20% with the highest predicted risk | 40% |

Probabilities are reasonably calibrated: in each tenth of predicted risk, the predicted and actual rates agree within about 1 to 2 percentage points (for example, the top tenth predicted 27.6% and 25.7% happened). The average predicted risk is 11.2%, and the actual rate is 11.0%.

## What to know before using it
- **Accuracy is not a useful measure here.** Only about 11 in 100 patients are readmitted, so a "no" for everyone is right 89% of the time. The model's real value is ranking: it moves the higher-risk patients toward the top, but it is far from sure about any single person. Treat the number as one input, not a verdict.
- **The model is modest.** An AUC of 0.68 means it is better than chance and better than the simple "average" guess, but many readmitted patients look low-risk to it.
- **Old data.** The records are from US hospitals in roughly 1999 to 2008 (this file has 73,200 stays). Care, coding and readmission patterns have changed since then. It has not been checked against current patients, and it should be re-tested on local data before real use.
- **Subgroups.** On the test set, the model ranks less well for older patients (AUC about 0.64 for ages 80 to 89, and about 0.55 for ages 90 and over, a small group) and for African American patients (0.66, against 0.68 for Caucasian patients). Its risk numbers were not separately checked for fairness, and it should not be used to decide access to care on its own.
- **Missing values.** Weight is blank for 97% of stays, and many other fields are often blank. Blank cells are allowed; the model handles them as "unknown", which is less precise.
- **Deaths.** The tool gives 0% for stays where the patient died in hospital. That is by rule, not a prediction.
- **Diagnosis codes.** Codes are ICD-9 (as in the source data). The page takes the code and groups it automatically.
- **Not clinical advice.** This is a statistical estimate from past records. It does not replace clinical judgement or local protocols.

## Reproducing
Run `python3 train.py` to rebuild `model.txt`, `categories.json` and the test metrics, then `python3 make_page_model.py` to rebuild `model_data.js` for the page. Uses one CPU core, a few minutes.
