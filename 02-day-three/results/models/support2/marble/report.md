# Six-month survival estimator: report

## What was built
A tool (`predict.py`) that gives each patient a percentage chance of being alive 6 months (182 days) after study entry. It was built from the 4,905 patients in `patients.csv`. Each patient in that file has a known outcome: 2,552 were alive after 6 months and 2,353 had died by then. Nobody was dropped for missing data, because the outcome is known for every patient.

The estimate is the average of two standard methods: a logistic regression (a weighted checklist of factors) and a gradient-boosted tree model (many small decision rules). Averaging the two was slightly better than either alone. Missing values are handled automatically, so a patient with blank fields still gets an estimate.

## How good it is
- Tested on patients the model had not seen (5-fold cross-validation, plus a separate 20% holdout): about 86% of the time, the model ranks a patient who survived above one who did not (AUC 0.86).
- Using a 50% cut-off, about 78% of predictions were correct (accuracy 0.78 to 0.79).
- The percentages are reasonably honest: among patients given about 90%, about 92% survived; among those given about 10%, about 6% to 9% survived. Predictions in the middle range (around 30% to 50%) are the least precise.
- Expected accuracy on new patients is a little lower than these tests, because real use can differ from the data it was built on. The claim file uses the slightly lower figures.

## What matters most (plain words)
The strongest factors were:
- Whether a "do not resuscitate" order was in place, and when it was written. Patients with no such order did better.
- Cancer, especially metastatic cancer, and lung cancer, cirrhosis (liver disease) and the other illness groups in the data.
- The severity scores at admission (APS III score, average TISS score, and the coma score). Higher severity means lower chances.
- Older age and being male were linked to lower chances, each by a smaller amount.

These are associations found in the data, not proof that changing one of them would change the outcome.

## Things you should know before using it
1. **The data is old.** It comes from a study of seriously ill hospital patients in the United States in the early 1990s. Medicine has changed since then, so the percentages may be off for patients treated today or in other countries.
2. **It is a guide, not a diagnosis.** It should not be used alone to decide on treatment, to limit care, or to decide who gets a bed. A doctor needs to look at the whole patient.
3. **Some inputs were left out on purpose.** Things recorded during or after the hospital stay, such as hospital charges, length of stay, whether the patient died in hospital, and any follow-up information, would reveal the answer. They are not used, so they should not be filled in for new patients.
4. **Blank fields are fine but less precise.** Many lab values are blank for about a third to half of patients. The model fills them with typical values, so an estimate with many blanks is less reliable.
5. **Check the numbers against a doctor's judgement.** If a result looks odd (for example, a very high percentage for a patient who seems very unwell), treat that as a reason to look again, not as the answer.

## How to use it
Run `python3 predict.py new_patients.csv out.csv`. The input file should have the same columns as `patients.csv` (the outcome columns can be left out or left empty). The output has one column, `p_alive_6m`, with a value between 0 and 1 for each patient, in the same order. The trained models are saved in the `model` folder next to `predict.py`.
