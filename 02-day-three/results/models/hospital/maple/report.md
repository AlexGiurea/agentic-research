# Six-month survival estimate for very ill patients

## What this is

You asked for a percentage for each new patient: the chance that the patient is still alive six months (182 days) after they arrive in hospital.

I built a tool that reads one row per patient and gives that chance as a number from 0 to 1. Multiply by 100 to get a percentage. For example, 0.73 means "about 73 out of 100 patients like this one are alive after six months."

It was built from the 6,000 patients in `patients.csv`, who arrived between January 2021 and January 2024. About half of them (50%) were alive at six months.

## How to use it

Put the new patients in a file with the same columns as `patients.csv`, one row per patient. Any cell can be empty. Then run:

    python3 predict.py new_patients.csv out.csv

The result file `out.csv` has one column, `p_alive_6m`, with one number per patient in the same order. The tool needs the file `model.json` that sits in the same folder. It takes well under a second for thousands of patients.

## What it uses

The tool only uses what is known when the patient arrives or by day 3 of the stay: age, sex, how they came in, the main reason for the stay, living situation, the first day and third day readings (pulse, breathing, blood pressure, oxygen, blood tests such as kidney function and lactate), and similar early facts.

It deliberately ignores anything that happened later in the stay or after it, such as where the patient went, whether they died, the date of death, feeding tube and palliative care dates, ward moves, costs, and how many antibiotic days were given. Those would give away the answer, so they are not allowed to influence the prediction.

## What matters most (in plain words)

These are the strongest signals in the data. The numbers are the share of patients still alive at six months in each group, from the hospital records.

- **Age.** This matters most. Under 60: 73% alive. 60 to 69: 57%. 70 to 79: 45%. 80 to 89: 33%. 90 and over: 20%.
- **Kidney function on day 3 (eGFR).** Higher is better. Under 30: 10% alive. 30 to 59: 28%. 60 to 89: 55%. 90 and over: 81%.
- **Main reason for the stay.** Advanced cancer had the lowest survival (32% alive). Major bleeding had the highest (59%). Liver failure (43%) also lowered the chance; heart failure, pneumonia, sepsis, stroke and kidney failure were in between.
- **Breathing rate on day 3.** Fast breathing is a warning sign. Up to 20 breaths a minute: 60% alive. Over 25: 28%.
- **Pulse on day 3.** A faster pulse on day 3 means a lower chance.
- **Confusion on day 3.** Confused patients: 30% alive. Not confused: 56%.
- **Other things that push the chance down or up:** lower albumin (a blood protein) and a lower nutrition score, more days of fever in the first three days, higher lactate and higher CRP (blood markers of illness), and a higher blood pressure reading on day 3 are linked with a lower chance.

These factors overlap. For example, older patients often have weaker kidneys. The model looks at all of them together, so the single numbers above are not the full picture for one patient.

Sex made no meaningful difference (50% of women and 50% of men were alive at six months).

## How good it is

I tested it in two ways:

- **Mixed test (cross-checking):** the model was trained on part of the data and tested on the rest, five times over. It correctly ranks a random alive patient above a random patient who died about 82% of the time (AUC 0.82). At a 50% cut-off it was right for about 74 patients in 100.
- **Later patients:** trained on patients who arrived before July 2023 and tested on the later ones. Results were very similar: AUC 0.81, right for about 73 in 100.

The percentages are also well matched to reality. Across ten equal groups of patients, the predicted chance and the real share alive were close throughout. For example, the group rated about 6% was alive 7% of the time, the group rated about 56% was alive 55%, and the group rated about 92% was alive 92%.

## What you should know before using it

1. **It is a guide, not a decision.** About one prediction in four will be on the wrong side of 50%. Predictions in the middle range (around 30% to 70%) are the least certain. A clinician should always make decisions using the full picture for each patient.
2. **It was learned from one hospital's records, 2021 to 2024.** It may not work the same way in another hospital, a different year, or a different group of patients. Before using it somewhere new, check it against that place's own records.
3. **Missing information is filled in with typical values.** Blank cells are replaced by the typical value from the training data. Predictions for patients with many blanks are less reliable.
4. **Some dates in the file look wrong.** About 85 "last contact" dates fall after today's date (25 December 2026), and some go as far as November 2027. This does not change the six-month results, because every patient arrived before January 2024 and every patient still alive had at least 200 days of follow-up. But someone should check how those dates were entered.
5. **Privacy.** The tool does not need names. Keep `patients.csv` and any new patient files on a secure computer, since they hold health information.

## Files in this folder

- `predict.py` - the tool.
- `model.json` - the numbers the tool uses (no need to open this).
- `claim.json` - the honest expected performance: AUC 0.81 and accuracy 0.73.
- `work/train.py` - the script that built the model from `patients.csv`, if it ever needs rebuilding.
- `work/metrics.json` and `work/effects.csv` - the test results and the size of each factor's effect.
