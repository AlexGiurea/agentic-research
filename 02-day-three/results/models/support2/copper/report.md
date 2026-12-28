# Six-month survival predictor: report

## What was built
A tool that reads one patient's details and gives a percentage: the chance that the patient is still alive 182 days (about six months) after the study started.

- `predict.py` is the tool. Run it as `python3 predict.py new_patients.csv out.csv`. The input has the same columns as `patients.csv`; any cell can be empty. The output is one column, `p_alive_6m`, with a value between 0 and 1 per patient.
- `model.joblib` is the saved model. `features.py` holds the shared cleaning code. `train.py` rebuilds the model from `patients.csv`.

The model averages two methods: a logistic regression (a simple, readable formula) and a gradient-boosted tree model (LightGBM). Averaging the two was slightly better than either alone.

## How good it is
Each of the 4,905 patients in the spreadsheet has a known outcome: alive or dead at 182 days. Every patient was used exactly once for testing, in 5 rounds, where the model was trained on the other 4/5 and then scored on the patients it had never seen.

- Accuracy at the 50% cut-off: about 72% (range 71% to 73% across the 5 rounds).
- AUC (how well it ranks patients from higher to lower risk): about 0.79 (0.78 to 0.80).
- Calibration is good: among patients given roughly a 30% chance, about 31% were alive; among those given roughly 80%, about 81% were alive.
- About a third of patients get a confident answer (below 30% or above 70%). For those, the 50% cut-off was right about 87% of the time. Patients in the middle range are much less certain.

## What matters most (in plain words)
The model is a statistical estimate, not medical advice. Large effects in the data include the patient's illness group, how sick they were on the admission scores (such as the coma score and the APS severity score), age, and the day-3 blood and lab results (for example, blood pressure, heart rate, and creatinine). Older patients, patients with higher APS scores or a high coma score, and patients admitted with coma or multi-organ failure with cancer had lower chances (about 24% to 26% alive for those two diagnosis groups, against about 73% for heart failure).

## What to know before using it
- **Use it as a rough guide only.** About 28% of patients are wrongly called at the 50% cut-off. Do not use it alone for a decision about treatment or care.
- **Data source and age.** The spreadsheet looks like a study from the early-to-mid 1990s in US hospitals. Current treatments and survival rates may be different, so predictions for today's patients may be off, possibly a lot.
- **Missing values.** Many lab results are missing for a sizeable share of patients (up to about half for some tests). The tool fills them with typical values and records that the value was missing, so it still works with blanks. A patient with many blanks gets a less reliable answer.
- **Impossible values** (for example, a temperature of 5 degrees) are treated as missing.
- **Leftover information was removed on purpose.** Columns that are only known after the outcome or after the stay were not used: death, days of follow-up, death in hospital, days to discharge, hospital charges and costs, the average treatment score over days 3 to 25, the 2-month functional status, and the "do not resuscitate" fields. Using them would make the tool look better than it really is.
- **Each patient is scored on their own.** Results do not depend on the other rows in the file.
- **Speed.** Scoring 200 patients takes a few seconds on one CPU core.

## Files in this folder
`predict.py`, `model.joblib`, `features.py`, `train.py`, `experiment.py` (the comparison of the two methods), `claim.json`, and this report.
