# Six-month survival estimate: what was built and how far to trust it

## What it is

A tool that takes one hospital patient's details and gives a percentage: the estimated chance that the patient is still alive 6 months (182 days) after the study started.

It was built from the spreadsheet `patients.csv`, which holds 4,905 very sick hospital patients. About 52% of them were alive at 6 months and 48% had died by then. Each patient's outcome was known, so the tool learned from patients whose results were already recorded.

Two things were combined: a simple, easy-to-check statistical model (logistic regression) and a more flexible model that learns patterns from the data (gradient boosting). Their two estimates are averaged. Missing values are filled in with typical values from the data, and the tool notes which values were missing, because a blank can itself be informative.

The death date and follow-up columns are used only to work out the outcome during training. They are never used to make a prediction.

## How good it is

All numbers below are on patients the model did not see while it was being fitted.

- **5-fold cross-validation** (the data is split five ways, and each part is tested by a model trained on the other four): AUC 0.80 (plus or minus 0.01), accuracy 0.73 at a 50% cut-off.
- **Single 20% holdout** (981 patients kept aside): AUC 0.82, accuracy 0.75.
- AUC measures how well the tool ranks patients: 0.5 is a coin toss and 1.0 is perfect. Accuracy is the share of patients correctly called alive or not alive when the cut-off is 50%.
- **Calibration:** when the tool says about 30%, about 29% of such patients were alive; at about 90% the observed rate was about 92%. The percentages can be read as real chances, with errors of a few points.

Expected performance on new patients: AUC about 0.80 and accuracy about 0.73 (`claim.json`).

## What matters most

The strongest signals, in plain words:

1. **Severity scores** (APS III score and the coma score): higher means much lower chance of survival.
2. **Cancer that has spread** (metastatic cancer) and **lung cancer**: lower chance.
3. **Age**: older means lower chance.
4. **Diagnosis group** (for example sepsis, heart failure, COPD, liver disease): changes the picture.
5. **Do-not-resuscitate (DNR) order**: having no DNR order was linked to better odds. A DNR order is usually a sign that the medical team already expected the patient to die. It reflects a judgement, not a cause, so treat this factor with care.
6. **Lab values on day 3**, such as albumin, sodium, and blood pressure, add smaller amounts.

## What to know before using it

- **Old data.** The patients were treated in US hospitals in the early 1990s. Treatment and survival have changed since then, so the numbers may be too pessimistic or too optimistic for patients today.
- **Tested only on this data.** There was no separate hospital or later group to check against. Expect results to be a bit worse elsewhere.
- **Not medical advice on its own.** It gives a rough estimate. It does not know about new treatments, the patient's wishes, or things a doctor sees in person.
- **Blanks lower reliability.** Many lab values are missing for many patients. Predictions with lots of blanks are less certain. Leave a box empty if the value is unknown rather than guessing.
- **Middle-range estimates are uncertain.** Patients around 40% to 60% are genuinely hard to call; the model is least sure there.

## Files

- `predict.py`: `python3 predict.py new_patients.csv out.csv` writes one column, `p_alive_6m`, with a value between 0 and 1 per patient. Each row is scored separately, and the trained model is loaded from `model.pkl`.
- `page.py`: the simple page. Run `python3 page.py`, then open http://127.0.0.1:8000 in a web browser. Type in a patient, leave unknown boxes empty, and press Calculate.
- `model.pkl`: the trained model.
- `train.py`: rebuilds the model and the tests above from `patients.csv`.
- `claim.json`: the expected AUC and accuracy.
