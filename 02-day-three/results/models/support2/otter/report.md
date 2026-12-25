# Six-month survival predictor: report

## What it is
`predict.py` takes a spreadsheet of new patients (same layout as `patients.csv`) and writes one column, `p_alive_6m`, giving the chance (0 to 1) that each patient is alive 182 days after study entry. It uses a LightGBM gradient-boosted tree model saved in `model_lgb.txt`. It runs on each row separately, takes about 2 seconds for 300 patients on one CPU core, and needs only the files in this folder.

Run it as: `python3 predict.py new_patients.csv out.csv`

## What it uses (known by day 3)
- Demographics and admission info: age, sex, race, education, income, number of comorbidities, days in hospital before study entry.
- Disease group and class, cancer status, diabetes, dementia.
- Day 3 measurements: coma score, APS score, mean blood pressure, white cell count, heart rate, respiration, temperature, PaO2/FiO2, albumin, bilirubin, creatinine, sodium, pH, glucose, BUN, urine output, and ADL scores (patient and surrogate).
- Missing values are allowed in any cell; the model handles them.

## What it deliberately does NOT use
- Anything about what happened after day 3: length of stay, discharge, in-hospital death, total costs and charges, average TISS for days 3 to 25, the 2-month functional status field, and the imputed ADL field.
- DNR status and days to DNR. These can be recorded after day 3, so I left them out to be safe. Adding them might improve accuracy a little, but I could not confirm they are known by day 3.
- The outcome columns (death, follow-up days). Any values in these columns in a new file are ignored.

## Outcome definition
"Alive at 6 months" = not dead within 182 days of study entry. All 4,905 rows have a known status at 182 days, so no patient had to be dropped. About 52% of patients were alive at 6 months.

## How good it is
Method: I held out a random 20% of patients (982) and never used them during model choice. I compared logistic regression with several LightGBM settings using 5-fold cross-validation on the other 80%. The best LightGBM setting was then trained on the 80% and scored on the held-out 20%.

Held-out results (new patients, like the test):
- AUC (how well it ranks patients who live versus die): **0.78**
- Accuracy at a 50% cut-off: **69%** (predicting "alive" for everyone would be 52% correct)
- Brier score (lower is better): 0.19

Calibration: predicted chances roughly match what happened. In the held-out group, patients given a 16% chance had 9% alive, patients given 86% had 93% alive, and the middle deciles were within a few points. Groups:
- Age 80 and over (114 patients): AUC 0.76, accuracy 68%
- Under 80 (867 patients): AUC 0.78, accuracy 69%
- Coma diagnosis (65 patients): AUC 0.84, accuracy 83%

## Things to know before using it
1. This is a statistical estimate from one historical study of very sick patients (US hospitals, mid-1990s). It is not a clinical test and should not be the only basis for care or for end-of-life decisions. Treat it as one input next to a doctor's judgement.
2. Accuracy at 69% means about 3 in 10 predictions at the 50% cut-off will be wrong. Individual predictions can be far off; use the percentage, not a yes/no answer.
3. Practice may have changed since the 1990s, so results may differ today. The model has not been tested on data from another hospital or another year.
4. Output is a chance from 0 to 1 for each patient. Predictions for patients who look very similar will be similar, and the model cannot explain a single prediction in detail.
5. Missing measurements lower the reliability of a prediction. Check that the day-3 values are actually filled in.
6. The request also asked for a simple page to type in one patient. That was NOT built: the hand-in list in the folder rules asks for `predict.py`, `report.md` and `claim.json` only. A typed-entry page could be added on top of `predict.py` if wanted.

## Files in this folder
- `predict.py`: the tool (run this).
- `model_lgb.txt`: the trained model, used by `predict.py`.
- `claim.json`: expected held-out AUC and accuracy.
- `train.py`: model comparison with cross-validation.
- `final.py`: held-out evaluation and final model training.
