# Six-month survival estimate: report

## What was built

A scoring tool that gives, for one new patient, the chance that they are still alive 6 months (182 days) after they came in. It uses only what is known by day 3 of the stay (day 1 is the day the patient came in).

It was built from the 6,000 patients in `patients.csv` (arrivals from 2021 to early 2024). About half of them (50%) were alive at six months.

To use it, put the new patients in a file with the same columns as `patients.csv` and run:

    python3 predict.py new_patients.csv out.csv

The result file `out.csv` has one column, `p_alive_6m`, one row per patient in the same order. A value of 0.80 means an 80% chance of being alive at six months. Empty cells are allowed.

## How good it is

- **Ranking patients:** a score of 0.82 (AUC). 0.5 would be guessing and 1.0 would be perfect. The tool tends to give higher chances to the patients who really did survive.
- **Right or wrong at a 50% cut-off:** about 74 out of 100 patients are called correctly.
- **Honest test:** the numbers above were measured on patients the tool had not seen. The tool was trained on patients who arrived before 2023 and tested on those who arrived in 2023 and 2024 (2,029 patients). Result: 0.82 score and 74% correct. Cross-checking across the whole file gave the same picture (0.83 and 74%).
- **Match between predicted and real:** among patients the tool rated lowest, about 4% were alive at six months. Among those it rated highest, about 94% were alive. In between, the predicted chances match the real outcomes closely.
- **Across illnesses:** it works about equally well for each main reason for the stay (score between 0.79 and 0.83).

## Which things matter most

In plain words. These are links found in the data, not proof that one thing causes another.

**Linked to a lower chance of being alive at six months (higher risk):**
- **Older age.** This is the strongest single factor.
- **Poor kidney function on day 3** (low eGFR value).
- **Advanced cancer** as the main reason for the stay. Liver failure also adds some risk.
- **Seen by the palliative care team, or had a feeding tube, by day 3.** These mark serious illness; doctors choose them for sicker patients, so they signal how ill the patient is rather than cause the outcome.
- **Fast breathing and fast pulse on day 3.**
- **Confused on day 3.**
- **Low albumin (blood protein) and high lactate on day 3.**
- **Fever on many of the first 3 days.**

**Linked to a higher chance of being alive (lower risk):**
- **Could walk without help before the stay.**
- **Better nutrition score** (dietitian's score).
- **Higher blood pressure on day 3.**
- Admitted with **major bleeding or pneumonia**, which had better outcomes on average than the other main reasons, with advanced cancer the worst.

**Matter little:** sex, weight, whether they arrived by emergency, where they lived before, and the number of regular medicines.

## Things to know before using it

- **It is an estimate, not a clinical decision.** About one patient in four will be called wrongly. Use it to help see who may need closer attention, not to decide care alone.
- **It comes from one set of patients** (one hospital, arrivals 2021 to 2024). It may work less well in other hospitals, at other times, or with different patient groups.
- **Only day 3 information is used on purpose.** Things recorded later were left out, because they would not be known on day 3: total days on antibiotics, total cost, total nursing hours, the highest lactate level, the last physiotherapy score, number of ward moves, where the patient went after the stay, and dates of death or last contact. The patient number and arrival date are not used either.
- **Some dates in the file are later than today (25 Dec 2026).** About 85 patients have a "last contact" date after today, and 3 have a death date after today (up to 2027). The outcome for these was taken as recorded. Please check with whoever produced the file that these dates are right.
- **Missing values** are filled with typical values from the training data. Each patient is scored on their own row only; no patient is compared with others.
- **Expected results on new patients:** about 0.82 score and about 74% correct at the 50% cut-off (see `claim.json`).

## Files in this folder

- `predict.py`: the tool. Needs only the model file below.
- `model.json`: the saved numbers of the model.
- `claim.json`: the expected results.
- `scratch/train.py`: the script that built the model from `patients.csv`, for anyone who wants to repeat it.
- `report.md`: this report.
