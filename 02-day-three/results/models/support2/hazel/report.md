# Six-month survival prediction for hospital patients

## What was built
- `predict.py` gives each patient a percentage chance of being alive 6 months (182 days) after study entry. It uses only what is known by day 3: age, sex, the main disease group, cancer status, comorbidities, income and education, the day-3 severity scores (APS, coma score), the day-3 vital signs and blood tests, and the day-3 activity-of-daily-living answers. Missing values are fine.
- It averages three standard models: a logistic regression (a weighted checklist), and two gradient-boosted tree models (LightGBM and scikit-learn's HistGradientBoosting). Each patient is scored on their own; a batch of hundreds of patients runs in a few seconds on one CPU core.
- `train.py` rebuilds the saved model files from `patients.csv` if needed.

## What was left out on purpose
- Anything recorded after day 3 or that reveals the result: hospital death, length of stay, hospital charges and costs, the average severity score over days 3 to 25, the 2-month follow-up survey, and the timing of "do not resuscitate" orders (the "after admission" ones could come after day 3).

## How good it is
- Tested on all 4,905 patients with 5-fold cross-validation. Each patient was scored by a model that never saw them.
- Accuracy at a 50% cut-off: about 72%. Ability to rank patients (AUC): about 0.80, where 0.5 is a coin toss and 1.0 is perfect.
- The percentages are reasonably honest: among patients given about 30%, about 33% were alive; among those given about 90%, about 91% were.
- Strongest signals: higher severity scores (APS, coma score), metastatic or lung cancer, and older age all lower the chance of survival. Disease group matters a lot.
- Accuracy varies by group: about 77% for coma patients, about 68 to 70% for lung cancer, colon cancer and cirrhosis patients.

## What to know before using it
- The data is from a 1990s US multi-hospital study. Medicine and survival have changed since then, so the numbers may be too pessimistic or optimistic for today's patients. Check it on your own recent patients before relying on it.
- It is a statistical estimate, not a diagnosis. About 3 in 10 predictions will be wrong at the 50% cut-off, and single patients can be far from their estimate. Use it to support clinical judgement, not replace it.
- Missing data is common in this dataset (for example, the ADL questions and some blood tests). A missing value is treated as "unknown", and a patient with almost nothing filled in gets a near-average estimate. The less that is known, the less reliable the number.
- Values are only as accurate as the data entered. Accuracy was not separately checked for each race or sex group, so do not assume it is equally reliable for everyone.
