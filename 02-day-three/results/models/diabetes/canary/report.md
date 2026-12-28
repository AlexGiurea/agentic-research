# Report: 30-day return to hospital for diabetes patients

## What was built

- **predict.py** gives each stay a chance (0 to 1) that the patient is back in hospital within 30 days.
  Run it as `python3 predict.py new_patients.csv out.csv`. The output file has one column, `p_back_30d`, one row per stay, in the same order as the input.
- **model.txt** and **levels.json** hold the trained model and the category codes it uses. predict.py loads both from this folder.
- **train.py** rebuilds the model from patients.csv and prints the test numbers below.

The model is a gradient-boosted tree model (LightGBM). It was chosen over a simple logistic regression, which scored lower on the same test patients. Each row is scored on its own. Empty cells are allowed. Scoring 3,000 rows took about 3 seconds on one core.

The 30-day target is the `readmitted` column, with "<30" counted as back in hospital (about 11% of stays). Patient ID is used only to keep the same patient out of both training and testing. It is not a model input.

## How good it is

Patients were split into 80% for training and 20% for testing, so no patient was in both. The test group was scored once.

| Measure (test group, about one fifth of stays) | Value |
|---|---|
| AUC (how well it ranks higher-risk above lower-risk patients; 0.5 is chance) | **0.68** (95% range 0.67 to 0.70) |
| Accuracy at a 50% cut-off | **0.89** |
| Accuracy of always saying "not back in 30 days" | 0.89 |
| Share of stays scored 50% or higher | 0.2% |

What this means in practice:

- The model separates patients somewhat better than chance. It is useful for ranking patients by relative risk. It is not a sharp diagnostic.
- Accuracy at 50% is not a useful measure here. Only about 1 in 9 stays is a 30-day return, so a model that never flags anyone is about 89% "accurate". This model is no better than that at a 50% cut-off.
- The predicted chances are reasonably calibrated. In the test group, the predicted chance for the top tenth of patients was about 27%, and the observed rate was about 27%. The lowest tenth was about 3% predicted and 3% observed.

## Things to know before using it

1. **Use the chance, not a yes/no.** Judge a patient by how their chance compares with the average (about 11%), not by whether the number crosses 50%.
2. **It is based on old US data.** The records are from 1999 to 2008 hospital stays of people with diabetes. Current patients, other countries, or other hospitals may behave differently. Check the results on your own patients before relying on them.
3. **It is a statistical estimate, not medical advice.** It does not know about clinical details that are not in the spreadsheet. A clinician should make decisions.
4. **Not checked for fairness across groups.** The model uses race and gender as inputs, like the data does. I did not check whether accuracy differs between groups. Please do that before any real use.
5. **Weight is almost always empty** in this data (about 97% missing), so it has little effect.
6. **Not built:** the simple web page for typing in one patient was not built. The handoff list asks for predict.py, this report and claim.json. For one patient, put their details in a one-row CSV in the same layout as patients.csv and run predict.py on it.
