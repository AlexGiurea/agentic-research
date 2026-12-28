# Six-month survival estimate: report

## What was built
A tool that gives each patient a percentage chance of being alive 6 months (182 days) after they entered the study.
- `python3 predict.py new_patients.csv out.csv` reads new patients in the same layout as the spreadsheet (empty cells are fine) and writes one percentage per patient.
- The method blends two models that each look at the same information: a "decision tree" model (LightGBM) and a simple weighted-sum model (logistic regression). Averaging them was slightly more accurate than either alone and gave well-matched percentages.
- The model was trained on all 4,905 patients in the spreadsheet. Only the information recorded for each patient is used, not the outcome columns (death, days of follow-up).

## How good it is
I tested it on patients the model had not seen during training (5 rounds of testing, each round hiding a different fifth of the patients):
- **Accuracy at a 50% cut-off: about 72%.** About 7 in 10 patients were predicted correctly as alive or not alive at 6 months. The spreadsheet itself has 52% of patients alive at 6 months, so a blind guess would be right about half the time.
- **AUC (ability to rank patients from higher to lower risk): about 0.80.** 0.5 would be a coin toss and 1.0 would be perfect.
- **Calibration:** when the tool says about 30%, about 30% of those patients were alive; when it says about 90%, about 93% were alive. The percentages can be read as real chances, roughly.
- Individual predictions can still be far off. Treat each one as an estimate, not a verdict.

## What to know before using it
- **Old data.** These patients were recorded in the early-to-mid 1990s (US hospitals). Treatments have changed since then, so today's patients may have different survival rates. The tool should be checked against recent patients before it guides real decisions.
- **Only the first few days matter.** The spreadsheet records each patient's condition around day 3 in hospital. The tool needs those same measurements for a new patient; missing ones are handled by the model but make the estimate less reliable.
- **The key factors** (from the model's internal ranking, in plain terms): how severe the illness looked on the standard severity score (APS), the main diagnosis group, whether a "do not resuscitate" order was in place, how much daily living help the patient needed, the coma score, age, and whether cancer was present. Age on its own matters less than these.
- **It is a helper, not a decision-maker.** It does not know about the patient's wishes, new treatments, or the doctor's full picture. It should support a clinical judgement, not replace one.
- **Counting limits.** The tool does not give reasons for each estimate, and it has not been reviewed by a medical expert.

## Files
- `predict.py` - the prediction tool (run as shown above).
- `model.joblib` - the saved trained model used by `predict.py`. Keep it in the same folder.
- `train_final.py` - the script that trained and saved the model, in case it needs rebuilding.
- `claim.json` - expected accuracy (about 0.72) and AUC (about 0.80) on new patients.
