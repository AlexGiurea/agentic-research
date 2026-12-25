# Six-month survival estimate for very sick patients

## What was built
- **predict.py**: scores new patients. Run `python3 predict.py new_patients.csv out.csv`. It writes one column, `p_alive_6m`, the estimated chance the patient is alive 182 days after arrival. It takes well under a second for hundreds of patients on one core and uses only the files in this folder.
- **index.html**: a single page to type in one patient. Open it in a web browser. It needs no internet or server. Leave unknown answers blank. It gives the same numbers as predict.py (checked on 40 patients).
- **model.json**: the saved model (a logistic regression with 49 inputs). Both tools read it.
- **claim.json** and this report.
- **work/**: the scripts used to explore the data, compare methods and train the model. Not needed to use the tool.

The model is a logistic regression. It was chosen over LightGBM because it was slightly more accurate here and is simple enough to run in a browser page.

## Which information is used
Only what is known on day 3 (day 1 is the day the patient arrived). Used: age, sex, how they arrived, main reason for the stay, living situation, walking, long-term illnesses, medicines, earlier stays, falls, weight, dietitian score, pulse, breathing rate, blood pressure, oxygen, confusion, fever days, troponin, lactate, kidney function, albumin, haemoglobin and CRP.

Left out on purpose, because they only exist after day 3 or are totals for the whole stay: where the patient went and when they left, the bill, ward moves, nursing hours, the mobility score (last entry), the highest lactate, the antibiotic days, and the palliative care and feeding tube columns with their dates.

These left-out columns would have made the test numbers look better (AUC about 0.86 when the highest lactate, mobility or nursing hours were included), but they would not be available on day 3 for a new patient, so they would mislead.

## How accurate it is
"Dead within 182 days" was the outcome. About half of patients (49.7%) died within that time.

| Test | AUC | Accuracy at 50% cut-off |
|---|---|---|
| 5-fold cross-validation, repeated 3 times (main estimate) | 0.82 | 0.74 |
| Trained on 2021-2022 patients, tested on 2023-2024 (2,029 patients) | 0.81 | 0.73 |
| Age alone (for comparison) | 0.69 | - |

- AUC is how well the tool ranks patients who die above those who survive (0.5 is a coin toss, 1.0 is perfect).
- Accuracy 0.73 means about 1 in 4 patients is put on the wrong side of 50%.
- Predicted chances match what happened: in each tenth of patients, the predicted chance of death was within about 3 points of the real rate.
- Results were similar across main problems. The tool was weakest for kidney failure, liver failure and major bleeding (accuracy about 0.72) and strongest for heart failure (0.76).

## Things to know before using it
- **This is a rough guide, not a clinical decision.** Roughly one in four predictions on a 50% cut-off will be wrong, and it has not been tested in any other hospital or time period.
- **Blank answers make it less certain.** Blanks are filled with the typical value, so a patient with many blanks gets an estimate pulled toward the average. The tool does not warn about this.
- **Day count.** The 182 days are counted from arrival (day 1). If you wanted them counted from day 3, the answer would shift slightly.
- **Nutrition score.** The spreadsheet says "first entry" but not when it was taken. It was assumed to be known by day 3. Removing it changes accuracy by almost nothing.
- **Dates look wrong for some patients.** 85 patients have a last contact date after today (25 Dec 2026), some as late as November 2027, and 3 have death dates in the future. Check how these dates were recorded. They do not change the model much, but they suggest errors in the file.
- **Only 44 patients arrived in 2024**, so that part of the data is partial.
- **Missing values** are common for lactate (28%), nutrition score (25%), albumin (23%) and CRP (15%).
- The "blanked sample" test run during development was scored on patients the model had already seen, so its numbers are not a fair test. The cross-validation numbers above are the honest ones.
