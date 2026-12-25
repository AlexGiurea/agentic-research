# Six-month survival tool: report

## What was built
- **predict.py**: scores new patients. Run `python3 predict.py new_patients.csv out.csv`. It writes one column, `p_alive_6m`, the chance (0 to 1) the patient is alive 182 days after arrival, one row per patient in the same order. Each row is scored on its own. It takes about 1 second.
- **train.py** and **model.pkl**: `train.py` fits the model on `patients.csv` and saves it as `model.pkl`, which `predict.py` loads. Rerun `train.py` only if the data changes.
- **patient_risk.html**: a single page to type in one patient. Open it in any browser. It works offline and sends nothing anywhere. Leave a box blank if it is not known.
- **claim.json**: the expected performance on new patients (see below).

## What the model is
- Outcome: alive or dead 182 days after the arrival date, taken from `death_date`. Every patient without a death date was last heard from more than 200 days after arrival, so nobody had to be dropped for missing follow-up.
- Inputs: only what is known by day 3 of the stay (the day-1 and day-3 measurements, living situation, main reason for stay, and whether the palliative care team or a feeding tube were involved by day 3). The death date, last contact date and arrival date are not used as inputs.
- Method: logistic regression with missing values filled in and a flag kept for each missing value. I also tried LightGBM and a blend of the two. Logistic regression was as good or slightly better (AUC 0.830 vs 0.824 for LightGBM), and it is simple to check. Its probabilities are also well matched to what happened.

## How good it is
Measured on the 6,000 patients (about half were alive at 6 months):

| Test | AUC | Accuracy at 50% cut-off | Brier (lower is better) |
|---|---|---|---|
| 5-fold cross-validation (patients held out at random) | 0.83 | 0.745 | 0.169 |
| Time split (model trained on the earlier 80% of arrivals, tested on the latest 20%) | 0.83 | 0.740 | 0.168 |

- Calibration (5 groups of patients sorted by predicted chance): predicted 9% alive, 9% actually alive; 30% vs 32%; 52% vs 51%; 72% vs 70%; 89% vs 89%.
- About 42% of patients get a clear answer (below 20% or above 80%), and those are right about 89% of the time.
- By main reason for stay, AUC ranged from 0.79 (major bleeding) to 0.84 (advanced cancer).

## Things to know before using it
- It is a statistical estimate from past patients. It is one input for care decisions, not a decision on its own.
- It was built and tested on this one set of records (arrivals from January 2021 to January 2024). Its accuracy on patients from other hospitals or later years is not known. Check it on new cases before relying on it, and rebuild it if the patient mix changes.
- The palliative care and feeding tube inputs are as recorded by day 3. Using them for a patient before day 3 would not match how the model was built.
- Blank boxes are handled, but the fewer values given, the less reliable the estimate.
- Some dates in the file look odd: the last-contact dates run to late 2027, which is after the date this work was done. This does not change the outcome labels, but the source records should be checked.
- No names or other identifying details are used or shown.

## Where the numbers came from
Test figures come from `train.py`, run on `patients.csv`. The calibration and subgroup checks were run in a scratch analysis and are not kept as separate files.
