# Six-month survival estimate: report

## What was built

A model that gives, for one patient, the chance that they are still alive 182 days after they came in.

- **Model:** logistic regression (regularised, 45 inputs after cleaning). It was compared with LightGBM, which did slightly worse (AUC 0.807 vs 0.812 on the later-arrivals test), so the simpler model was kept.
- **Data:** the 6,000 patients in `patients.csv`, arriving January 2021 to January 2024. About half (50.3%) were alive at 182 days.
- **Use:** type a patient into `index.html` (open it in any web browser; no internet needed), or run `python3 predict.py new_patients.csv out.csv` for many patients at once. Both use the same saved model (`model.pkl`).

## Which information is used

The model uses only what is known early in the stay: details from before admission, the day 1 and day 3 readings, and the day 3 blood tests. These are the 26 boxes on the page.

Some columns were deliberately left out, because they describe what happened during or after the stay, so they would give away the answer:

- where the patient went (`left_to`), and the dates of leaving, death, last contact, palliative team and feeding tube
- total cost of the stay (`bill_eur`), ward moves, total antibiotic days, average nursing hours, and the last physiotherapy score
- highest lactate during the stay, and whether palliative care or a feeding tube was used

This choice matters a lot. For a check only, adding those columns raised the apparent accuracy to AUC 0.89, which is a sign they leak the outcome. That number is not a fair expectation for a new patient and the model does not use them.

The patient ID and arrival date are not used.

## How good it is

Two tests, both on the same 6,000 past patients:

| Test | Patients | AUC (ranking) | Accuracy at 50% cut-off |
|---|---|---|---|
| Later arrivals (trained on earlier ones, tested on arrivals from July 2023) | 1,064 | 0.81 | 74% |
| Five-fold cross-check (random splits of all patients) | 6,000 | 0.82 | 74% |

- AUC 0.81 means that if you take a random patient who survived and one who died, the model gives the survivor the higher chance about 81% of the time.
- The probabilities are reasonably well calibrated. In the later-arrivals test, the average predicted chance in each tenth of patients was close to the share who actually survived (for example, predicted 0.47 vs observed 0.52, and predicted 0.93 vs observed 0.93 for the highest tenth).
- Accuracy by reason for stay ranged from about 72% (liver failure, major bleeding) to about 76% (heart failure, advanced cancer).

The expected performance on new patients is a little lower than these numbers, so `claim.json` states AUC 0.81 and accuracy 0.73.

## Things to know before using it

- **It is an estimate, not a decision.** About 1 in 4 patients is classed wrongly at a 50% cut-off. Use it to support judgement, not replace it.
- **It learned from 2021 to 2024 patients from one data set.** If practice has changed since, or the patients differ (for example, a different hospital or ward), check it on recent patients before relying on it.
- **Treatment and goals of care are not in the model.** Decisions such as palliative care, escalation limits or a change in treatment can change the outcome, and they are not known when the model is used early in the stay.
- **Missing data is handled automatically.** Any box can be left empty. Missing values are filled with typical values, and for several measurements the model also takes the fact that they were missing into account. Some measurements are often missing (lactate about 28%, nutrition score about 26%, albumin about 23%), so an empty box is not unusual.
- **Some dates in the file are in the future.** About 85 "last contact" dates and 3 death dates fall after today's date (25 December 2026), for example into 2027. These look like data-entry or system-date errors. They do not affect the outcome used here (only deaths within 182 days of arrival, all for arrivals up to 2024), but they should be checked at the source.
- **Follow-up is complete.** Every patient still alive had at least 200 days of contact, so no outcomes were guessed.

## Files

- `index.html`: the page to type a patient into.
- `predict.py`: scores new patients from a CSV file (`python3 predict.py new_patients.csv out.csv`).
- `model.pkl`: the saved model used by `predict.py`.
- `claim.json`: expected AUC and accuracy on new patients.
- `work/`: the scripts used to compare models, test the page against `predict.py`, and produce these numbers.
