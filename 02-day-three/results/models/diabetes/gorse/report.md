# Report: chance of coming back to hospital within 30 days (diabetes patients)

## What was built

A computer model that looks at one hospital stay and gives a percentage: the chance that the patient is back in hospital within 30 days of leaving. It was trained on the 73,200 hospital stays in `patients.csv` (51,518 different patients). About 1 in 9 stays (11%, or 8,059 stays) were followed by a return within 30 days.

To score new patients, run this in the folder:

    python3 predict.py new_patients.csv out.csv

`new_patients.csv` has the same columns as `patients.csv`, one patient per row. Empty cells are fine. The output `out.csv` has one column, `p_back_30d`, with a number between 0 and 1 for each row (0.10 means a 10% chance). If the file has a `readmitted` column, it is ignored. The model needs only Python 3 with pandas, numpy and lightgbm. It scores about 2,000 rows in roughly one second.

## How good it is

How the test was done: the data was split into 5 parts, and each part was scored by a model trained on the other 4. Each patient was kept in one part only, so the test measures how well the model works on people it has never seen.

- **Ranking ability (AUC): about 0.68.** On a scale from 0.5 (no better than a coin toss) to 1.0 (perfect), this is modest. The model does put higher-risk patients above lower-risk ones, but it is far from certain for any one person. The five parts scored between 0.67 and 0.69.
- **Average percentages are right.** Patients were grouped into 10 bands by their predicted chance. In each band, the predicted chance matched the real return rate closely (for example, the top band was predicted at 26% and 27% came back; the bottom band was predicted at 3% and 3% came back).
- **Accuracy: about 89%, but this number is misleading.** At a 50% cut-off, the model flags only about 0.1% of stays as likely to return. Predicting "no return" for everyone would also be 89% accurate. Use the percentage, not a yes/no answer.
- **Typical range.** Most predictions fall between about 2% and 30%. The highest was 73%.

Expected performance on new patients (saved in `claim.json`): AUC 0.67, accuracy 0.89 at a 50% cut-off.

## What matters most (in plain words)

These come from the model's own explanations. They describe links found in this data. They do not prove that changing any of them would change the outcome.

1. **Number of previous hospital stays in the past year.** The more stays, the higher the chance of coming back. This is the strongest factor. Someone with 3 or more earlier stays had about a 25% chance, compared with 8% for someone with none.
2. **Where the patient went after leaving.** Going home is linked to a lower chance. Going to a rehab unit is linked to a higher chance. Patients who died in hospital are scored almost at zero, since they cannot come back.
3. **Age.** Older patients have a somewhat higher chance, up to about the 70s. Patients under 20 have lower chances.
4. **How much care was needed during the stay.** More days in hospital, more medicines, more diagnoses and more lab tests are each linked to a higher chance.
5. **Main illness.** Heart and blood vessel problems (circulatory) as the main diagnosis are linked to a higher chance.
6. **Diabetes medicines.** Taking insulin, and changes to diabetes medicines during the stay, are linked to a higher chance. More diabetes medicines taken are linked to a higher chance.
7. **Outpatient visits in the past year.** This one points the other way: more clinic visits are linked to a lower chance. It may reflect how follow-up care is arranged rather than a direct effect, so treat it with caution.
8. **Blood sugar and A1C test results.** Very high blood sugar readings (above 200 or 300) are linked to a higher chance. High A1C results are linked to a slightly lower chance. These links are small and may reflect how the tests were used rather than a direct effect.

## Things to know before using it

- **It is a rough guide, not a diagnosis.** A 25% score does not mean a patient will return, and a 3% score does not mean they will not. Use it to help decide who may need extra follow-up. Do not use it alone to make treatment or discharge decisions.
- **The records are old.** They use ICD-9 diagnosis codes, which have been replaced in current systems. The model may be less accurate for patients treated today, or in other countries.
- **It only sees what is in the file.** It does not know about social situations, home support, or how well the patient is managing at home, which often affect readmission.
- **Missing information is common.** Weight is missing for about 97% of rows, so the model in practice does not use it. The medical specialty and payer are often blank, and the model treats a blank as its own group.
- **Deaths are included in the training data.** If a new patient died in hospital, the score is not meaningful. Such patients should be excluded before scoring.
- **Fairness across groups was not checked.** I did not test how well the model works separately for different races, genders or age groups. Check this before relying on it for any group.
- **Some patients appear more than once.** 12,131 patients have more than one stay in the data. The test kept each patient in one part only, so the scores above reflect new patients.
- **Nothing outside this folder was used.** The model learned only from `patients.csv`. No internet data or outside tools were used.

## Files in this folder

- `predict.py` - scores new patients. Run it as shown above.
- `model.txt` - the trained model.
- `features.json` - the list of inputs and category groups the model uses.
- `claim.json` - the expected performance figures.
- `report.md` - this report.
