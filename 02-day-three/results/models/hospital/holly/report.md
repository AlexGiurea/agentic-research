# Six-month survival estimate for hospital patients

## What was built
A small scoring tool. For each new patient it gives a percentage chance that the patient is still alive six months (182 days) after arriving at hospital.

- `predict.py` reads a file of new patients in the same layout as `patients.csv` and writes one chance per patient to `out.csv`. Run it as `python3 predict.py new_patients.csv out.csv`.
- `model.json` holds the saved numbers the tool uses. `train_model.py` rebuilds it from `patients.csv`.
- The model is a logistic regression, a standard and transparent method. It uses 41 pieces of information per patient: age, sex, how the patient arrived, the main reason for the stay, living situation, mobility, long-term illnesses, medicines, earlier stays, vital signs and blood results on day 1 and day 3, oxygen support, and confusion.
- Each patient is scored on their own. The tool takes under a second for 6,000 patients on one CPU core.

## How good it is
Of the 6,000 patients in the file, 50% were alive at six months.

- **Accuracy at a 50% cut-off:** about 73 to 75 out of 100 patients are called correctly (tested on patients the model had not seen: 74.6%; cross-validation: 73.4%).
- **Ranking ability (AUC):** about 0.81 to 0.83, where 0.5 is a coin toss and 1.0 is perfect. Patients the tool puts in the top fifth of scores really were alive about 88% of the time, and those in the bottom fifth about 11% of the time.
- **Calibration:** the percentages match what happened reasonably well across the range (for example, patients scored around 72% were alive about 70% of the time).
- **Newer patients:** trained on the earlier 75% of admissions and tested on the most recent 25%, the tool scored AUC 0.81 and accuracy 73%. So it still works on later patients, though not quite as well as on a random split.

## What to be careful about
1. **Only admission-time information is used.** The file also records things that happen during the stay (where the patient was discharged to, total bill, how many ward moves, palliative care referral, antibiotic days, nurse hours). Some of these reveal the outcome, for example "discharged: died". Including them makes the score look much better (AUC about 0.90), but that would be cheating for a tool meant to be used when a patient arrives. They are deliberately left out.
2. **Each number is a probability, not a verdict.** About one in four predictions will be wrong at the cut-off, and some individual patients will be scored far from what happens. Do not use it alone for decisions about treatment or care. It is best as one input for planning and discussion.
3. **Missing information is handled, but it lowers confidence.** Blanks are filled with typical values and the fact that a value was missing is noted. A row with almost nothing filled in gets a middling score near 50%, which means "unknown", not "likely to survive".
4. **It has only been tested on this file.** It came from one set of patients admitted between January 2021 and January 2024. It may not transfer to other hospitals, other years or different patient mixes without re-checking.
5. **Check the dates in the file.** Some death and last-contact dates run into 2027, which is later than today's date (25 December 2026). This could be a data-entry issue or a future extract. The tool does not depend on those late dates for the score, but whoever owns the data should confirm them.
6. **Patient number is not used.** Neither is any date after the day-3 measurements.

## Files
- `predict.py`, `model.json`: the tool.
- `train_model.py`: rebuilds `model.json` from `patients.csv`.
- `claim.json`: the expected performance on new patients.
