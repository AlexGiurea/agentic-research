# Six-month survival estimate: what was built and how good it is

## What it is
A tool that gives, for each patient, the chance that the patient is still alive 182 days (about six months) after arrival.

- `predict.py` takes a spreadsheet of new patients in the same layout as `patients.csv` and writes one number per patient between 0 and 1 (`p_alive_6m`).
- `predict_patient.html` is a simple page: open it in a web browser, type in one patient's details, and press Estimate. It runs on the computer, with no internet needed.

The method is a logistic regression (a standard, transparent statistical model) on about 45 inputs. Other methods (gradient-boosted trees, LightGBM) were tried and did slightly worse, so the simpler model was kept.

## How good it is
Checked on the 6,000 patients in `patients.csv`:

| Check | AUC (0.5 = coin toss, 1.0 = perfect) | Accuracy at 50% cut-off |
|---|---|---|
| 5-fold cross-validation (patients the model had not seen), average of 3 random splits | 0.818 | 74% |
| Trained on 2021-2022 arrivals, tested on 2023-2024 arrivals (2,029 patients) | 0.811 | 73% |

- Accuracy here means the share of patients correctly called "alive" or "dead" at 6 months, using 50% as the cut-off. About one in four patients is misclassified at that cut-off.
- The numbers are close to the tests above, so the model is not just memorising the training data and holds up on later patients.
- Calibration is good: among patients given an estimate of about 7%, about 6% were alive at 6 months; among those given about 90%, about 92% were alive. The estimated percentages can be read as real chances.
- Performance is similar across men and women, and under and over 75 years old (AUC 0.79-0.82). It is lower for patients admitted with kidney failure or major bleeding (AUC about 0.78-0.79) and highest for heart failure (about 0.83).

## What to know before using it
1. **Use it with day-3 information.** The model was built on what is known about the patient by about day 3 of the stay (arrival details, vital signs on days 1 and 3, blood results on day 3, weight, and so on). Do not use it before those results exist, and leave a box empty if a value is genuinely unknown; the tool then fills in a typical value and says it is less reliable if very few boxes are filled.
2. **Things deliberately left out.** The palliative care team visit, the feeding tube, the total cost, the number of ward moves, the length of antibiotics and nursing hours, the final mobility score, the peak lactate and the discharge destination were not used. They happen during the stay or at its end, so they would reveal the outcome in advance and would make the tool look better than it is in real use.
3. **It is a decision aid, not a diagnosis.** It predicts the average chance for patients like this one. It does not see the treatment decisions or the wishes of the patient and family, and it cannot say what will happen to one particular person. Use it alongside clinical judgement.
4. **Tested in one hospital only.** It has not been checked on other hospitals or on a later period beyond 2024. Performance could be lower there, so check it on a sample of your own patients before relying on it.
5. **Data issues to check.** About 85 rows have a "last contact" date after today's date (25 December 2026), and 3 have a death date after today. These look like entry errors. They do not change the 6-month outcome for these patients, but the source records should be checked. Several blood results and nutrition scores are missing for 15-28% of patients; the tool fills in typical values for these and flags them.
6. **Outcome definition.** A patient counts as "alive at 6 months" if there is no recorded death within 182 days and the last contact was at least 182 days after arrival. Every patient in the file had enough follow-up to be classed one way or the other, so no patients were dropped.

## Files
- `predict.py` - the tool for a spreadsheet: `python3 predict.py new_patients.csv out.csv`
- `predict_patient.html` - the page for typing in one patient (built from `page_template.html` and `make_page.py`)
- `features_def.py` - how raw columns become model inputs (shared by training and prediction)
- `model_params.json` - the fitted model's numbers
- `train_final.py` - reproduces all the figures above from `patients.csv`
- `oof_predictions.csv` - each patient's out-of-sample estimate, for review
- `claim.json` - expected performance on new patients (AUC 0.81, accuracy 0.73)
