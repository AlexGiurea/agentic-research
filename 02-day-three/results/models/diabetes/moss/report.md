# 30-day return to hospital: what was built and how far to trust it

## What was built
A scoring tool (`predict.py`) that gives each patient a chance, between 0 and 1, of being back in hospital within 30 days of leaving. It learns from the rows in `patients.csv` (one row per hospital stay, diabetes patients). It uses the age, the length of stay, the number of tests, medicines and past visits, the main diagnoses, the type of admission and discharge, diabetes medicine changes, and the blood sugar and HbA1c test results. Each patient is scored on their own.

The model is a gradient-boosted decision tree model (LightGBM), trained on all rows. The trained model is saved in `model.txt`, with the category lists in `categories.json`. `train.py` rebuilds both from the spreadsheet.

Run it with:  `python3 predict.py new_patients.csv out.csv`
It writes one column, `p_back_30d`, in the same order as the input. It takes a couple of seconds for 2,000 patients on one CPU core.

## How good it is
- About 9% of stays in the file (4,499 of 50,424) end in a return within 30 days.
- Tested by hiding a fifth of the rows at a time and predicting them (5-fold cross-validation): **AUC about 0.66** (0.5 is a coin toss, 1.0 is perfect). That means that if you pick one patient who came back and one who did not, the tool ranks the one who came back higher about two times in three. This is a weak-to-modest signal, not a reliable answer for any single person.
- **Accuracy at a 50% cut-off is 91%.** This is the same as saying "no one comes back", which is right 91% of the time. The tool almost never gives anyone a score of 50% or more (about 1 in 10,000 patients in testing). So the 91% number does not show the tool is useful. Its useful output is the ranking and the score itself, not the yes/no answer.
- Highest scores in testing reached about 0.56, and about 4% of patients scored 0.2 or more.

## What you should know before using it
- **Do not use it alone to make decisions about care, discharge or money.** It is a rough guide to who may be at higher risk, based on past records. It does not know why someone is at risk, and it does not know what happened after the records end.
- **The results may be too optimistic.** The file has no patient ID, so the same person may appear more than once (for example, in several stays). The tests could then reward the model for remembering people it has already seen. The expected AUC in `claim.json` (0.65) is set slightly below the test result for this reason. Real results on new patients may be lower.
- **Check it on new patients before trusting it.** Use a set of recent stays that were not used to build the model, and compare the scores with what actually happened. If the hospital, the patients or the way data is recorded have changed, the results may not carry over.
- **Race is not used** on purpose, to avoid building a tool that treats groups differently because of race. Gender, age, diagnoses and medicines are used. Some of these may still act as proxies for other things.
- **Missing values are allowed.** Empty cells are handled. Many columns are often blank (weight is blank for most rows), so the tool has less to work with for those patients.
- **Ids and codes** (admission type, discharge type, diagnosis codes) are used as numbers. Unknown codes in new data are treated as missing rather than causing an error.

## Files in this folder
- `predict.py` - the tool you run on new patients.
- `train.py` - rebuilds the model from `patients.csv`.
- `model.txt`, `categories.json` - the saved model and category lists.
- `claim.json` - expected results on new patients (AUC 0.65, accuracy 0.91 at a 50% cut-off).
- `columns.txt`, `patients.csv`, `README.txt`, `request.txt` - the original files, unchanged.
