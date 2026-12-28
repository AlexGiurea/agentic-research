# Chance of being alive after six months: report

## What was built
A calculator that, for each new patient, gives a percentage chance of being alive 6 months (182 days) after the day they came in.

- To use it, put the new patients in a spreadsheet with the same columns as `patients.csv` (any cell can be empty), then run:
  `python3 predict.py new_patients.csv out.csv`
- The output file `out.csv` has one column, `p_alive_6m`. A value of 0.73 means a 73% chance of being alive after six months. Multiply by 100 to read it as a percentage.
- It takes about a second for 300 patients. It works on its own from this folder; the trained model is in `model.joblib`.

The model is a logistic regression (a standard, easy-to-check method). A tree-based model (LightGBM) did no better, so the simpler one was kept.

## How good it is
Tested on the 6,000 patients in `patients.csv`:

| Check | How well it sorts patients (AUC, 1.0 is perfect, 0.5 is a coin toss) | Share called correctly at a 50% cut-off |
|---|---|---|
| Mixed checks (5-fold cross-validation) | 0.82 | 74% |
| Learned on 2021-22 patients, tested on 2023-24 patients | 0.81 | 73% |

In plain words: the model usually ranks a patient who will survive above one who will not, and about 3 in 4 patients are called correctly. Roughly 1 in 4 will be wrong. Treat the numbers as a guide, not a certainty for any one person.

## What matters most (in plain words)
Ranked by how much the prediction gets worse when that one fact is hidden from the model:

1. **Age.** Older patients are less likely to be alive at six months. About 80% of patients aged 50 or under were alive, compared with about 20% of those over 90.
2. **Kidney function (eGFR, day 3).** Lower kidney function means lower survival. About 10% survived with eGFR 30 or below, compared with about 80% with eGFR above 90.
3. **Main reason for the stay.** Advanced cancer was the most serious: about 32% were alive at six months. Liver failure was next (about 43%). The other causes were around 50-60%, and major bleeding was the highest (about 59%).
4. **Confusion on day 3.** Confused patients had lower survival (about 30%, against about 56% for those not confused).
5. **Breathing rate and pulse on day 3.** Faster breathing and a faster pulse were linked to lower survival.
6. **Whether they could walk unaided before the stay.** Those who could not had lower survival (about 32%, against about 58%).

Smaller effects: albumin (a blood protein; higher is better), lactate and CRP (blood markers of illness; higher is worse), a longer run of fever in the first three days, and the nutrition and falls scores.

Things that made little difference: sex, where the patient came from, who they lived with, weight, and the number of home medicines.

## What to know before using it
- **Decision aid only.** It estimates a chance from past patterns. It is not a diagnosis and should not be the only basis for care decisions, prognosis talks with families, or resource decisions. A clinician should check any result against the full picture.
- **Only what is known early.** The model uses information from the start of the stay and up to day 3. Columns that only become known during or at the end of the stay were left out on purpose: length of stay, bill, last nurse and ward counts, antibiotic days, the highest lactate, the last mobility score, the palliative-care and feeding-tube dates, and the outcome columns. Including the in-stay columns would have looked better (AUC about 0.89), but those results are not available for a new patient at the time the chance is needed, so the score would be misleading.
- **Same hospital, same period.** The model was learned from one set of about 6,000 patients admitted from January 2021 to January 2024. It has not been tested in another hospital, another country, or a different year. Results may differ elsewhere, especially if the case mix changes.
- **Data quality points noticed.**
  - Three death dates and 85 "last contact" dates fall after the date this work was done (25 December 2026), and some are in 2027. These are kept as given; they do not affect the six-month label, which only needs to know whether death happened within 182 days.
  - The cut-off uses 182 days after arrival. Every patient without a recorded death had at least 200 days of follow-up, so no one had to be dropped for being followed up too briefly.
  - Some cells are empty (for example kidney function is never empty, but lactate, CRP, nutrition and mobility scores often are). The model handles blanks, and a blank can slightly lower confidence.
- **Single-core, no outside data.** Built only from `patients.csv` and the columns described in `columns.txt`.

## Files in this folder
- `predict.py` - the calculator (run it as above)
- `model.joblib` - the saved trained model used by `predict.py`
- `train.py` - retrains the model from `patients.csv` and prints the checks above
- `claim.json` - expected performance on new patients (AUC 0.81, accuracy 0.73 at a 50% cut-off)
