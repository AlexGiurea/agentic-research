# Report: 30-day return to hospital for diabetes patients

## What was built
A computer model that gives each hospital stay a score between 0 and 1: the chance the patient comes back to hospital within 30 days. It uses only the details of that one stay (age, weight, how they were admitted, how long they stayed, number of tests and medicines, diagnoses, diabetes medicines, past visits). Patient ID and encounter ID are not used. Each row is scored on its own.

To use it on new patients, run:
`python3 predict.py new_patients.csv out.csv`
The output file has one column, `p_back_30d`, with one row per patient in the same order. It takes a few seconds for a whole file. Empty cells are allowed.

Files: `predict.py` (the scorer), `model.txt` and `model_meta.json` (the trained model), `train.py` (how it was trained), `cv_summary.json` (the test numbers).

## How good it is
- Trained on the 73,200 hospital stays in `patients.csv`. About 11 in 100 of these stays ended in a return within 30 days.
- Tested on patients the model had never seen, split by patient so the same person never appears in both training and testing. Results were checked over 5 separate splits.
- **Ranking ability (AUC): about 0.67** (0.67 on average, varying by about 0.01 between splits). 0.5 is a coin toss and 1.0 is perfect, so this is only modestly better than chance.
- **Practical use:** if you look at the 10% of stays the model rates highest, they contain about 24% of the actual 30-day returns. The top 20% contain about 39%.
- **Accuracy is misleading here.** At a 50% cut-off the model is right about 89% of the time, but simply saying "no one comes back" is also right about 89% of the time. The model almost never gives anyone a score above 50%, so it does not flag individual patients with confidence.

## What you should know before using it
1. **Trust it as a rough ranking, not a diagnosis.** It is better than guessing, but it misses most people who do come back. Do not use it alone to decide on care, discharge, or payments.
2. **The data is old and specific.** It covers hospital stays of diabetes patients in the US, mostly from about 1999 to 2008. It may not match your patients today or in other countries. It has not been checked against any other data.
3. **Missing information is common.** Weight is missing for almost all rows, and medical specialty and payer are often blank. The model handles blanks, but scores for incomplete rows are less reliable.
4. **Scores are estimates.** The 0-to-1 numbers are roughly calibrated to the rate seen in the data (the average predicted chance is about 11%, same as the real rate), but they will drift if the people or hospital practices change.
5. **Privacy.** The model file holds no names or IDs, but the original data is about real patients. Handle `patients.csv` according to your rules.
