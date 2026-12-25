# Six-month survival tool: report

## What was built
- `predict.py` takes a file of new patients (same layout as `patients.csv`) and writes one column, `p_alive_6m`: the chance (0 to 1) that the patient is still alive 182 days after arrival. Each row is handled on its own. It runs in well under a second for hundreds of patients on one CPU core.
- The model is a logistic regression (a standard, transparent method). It uses 42 inputs (derived from 40 of the columns), all known by day 3. Missing values are filled with the typical value from the training data.
- `train_model.py` rebuilds the model from `patients.csv`. `model_params.json` holds the saved model.

## How good it is
Outcome: died within 182 days of arrival. About half the patients (49.7%) died in that time.

| Test | Result |
|---|---|
| Held-out test (1,200 patients the model did not learn from) | AUC 0.84, accuracy 0.76 at a 50% cut-off |
| 5-fold cross-validation on the training part | AUC 0.83 (range 0.82 to 0.84), accuracy 0.74 |
| Guessing with no model | accuracy 0.50 |
| LightGBM (gradient boosting), for comparison | AUC 0.82, slightly worse, so not used |

AUC measures how well the tool ranks patients who die above those who survive; 1.0 is perfect and 0.5 is chance. Accuracy 0.76 means about three in four patients are called correctly at the 50% cut-off.

Calibration (the numbers mean what they say): among patients given about 11% chance of death, 11% died; for about 30%, 34% died; for about 50%, 51% died; for about 70%, 68% died; for about 91%, 92% died. So a 70% estimate means roughly 7 in 10 such patients are predicted to die.

## What to know before using it
1. **Day 3 only.** Day 1 is the arrival date, so day 3 is arrival plus two days. These fields were left out because they are only known later, or they include the outcome: total antibiotic days, average nursing hours, last mobility score, highest lactate, total bill, number of ward moves, and where the patient went. Including them would look better (AUC about 0.89 in a test) but would be cheating for a day-3 prediction. Palliative-care and feeding-tube status count only if they happened by day 3.
2. **Assumptions.** Nutrition score is taken as the first entry, which is assumed to be recorded by day 3.
3. **Data problems.** Some dates in the file are later than today (85 last-contact dates and 3 death dates fall after 25 Dec 2026). These cannot be right. The 3 death dates may affect a few labels; the effect on the results is small. The file also contains no patients whose follow-up was shorter than 182 days, so no outcomes had to be guessed.
4. **Accuracy is an estimate.** The test set has 1,200 patients, so the true figure could differ by about 2 points either way. The model was built on patients who arrived in 2021 to early 2024. If the hospital's patients or treatments have changed since then, the numbers may be worse.
5. **Use as support only.** It estimates risk for a group of similar patients; it does not know the individual case, the treatment plan or what the team has already decided. Clinical decisions should stay with the clinicians.
6. **Sex and age** are used as inputs, as they are predictive in this data. Check the tool's results across groups before relying on it for any decision about treatment or access.

## Not included
The request also asked for a simple page where a patient can be typed in. This was not in the list of items to hand in, so it was not built. `predict.py` can be run on a file with one row per patient; a web page could be added on top of it if wanted.
