# Six-month survival estimate for very ill hospital patients

## What was built
A small program, `predict.py`, that gives each new patient a percentage chance of being alive 6 months (182 days) after entering the study. You run it like this:

    python3 predict.py new_patients.csv out.csv

The output file has one column, `p_alive_6m`, with a number from 0 to 1 for each patient (0.70 means a 70% chance of being alive at 6 months). It uses only what is known by day 3 of the hospital stay. The model is saved in `model.joblib` in this folder. It is a mix of two standard methods: a simple statistical formula (logistic regression) and a decision-tree method (LightGBM). Averaging them was slightly better than either alone. Missing values are fine; any cell can be empty.

Your data has 4,905 patients. About 52% were alive at 6 months.

## How good it is
Each number below comes from testing on patients the model had not seen during training (5-fold cross-validation):

- **Ranking (AUC): about 0.80.** If you pick one patient who survived and one who did not, the model gives the survivor the higher score about 80% of the time. Chance alone would be 0.50.
- **Accuracy at a 50% cut-off: about 72%.** Out of 100 patients, it calls about 72 correctly as "likely alive" or "likely not alive".
- **The percentages are realistic.** Among patients given about 10-20%, 13% were alive; among those given about 60-80%, 70% were alive; among those given 80-100%, 88% were alive. So "70%" really means about 7 in 10 patients like this one.

I expect slightly lower results on new patients, about AUC 0.78 and accuracy about 70%.

## What matters most (in plain words)
Ranked by how much the score gets worse when that piece of information is removed:

1. **APS score** (a standard severity score of how sick the patient is). Higher score, lower chance of survival. Patients in the top quarter of this score were alive at 6 months only 28% of the time, compared with 65% in the bottom quarter.
2. **Cancer status** (spread to other organs, "metastatic", is the worst). Alive at 6 months: 59% with no cancer, 42% with cancer that has not spread, 37% with spread cancer.
3. **Coma score.** Alive: 60% with no coma signs, 14% with the highest coma scores.
4. **Age.** Older patients did worse: about 60% alive in the youngest quarter, about 46% in the oldest.
5. **Main illness group.** Coma and "multi-organ failure with cancer" groups did worst; heart failure did best.
6. **Daily-activity and blood-pressure, blood, and lab results on day 3.** These matter a little each.

## Things to know before using it
- **This is a statistical estimate, not a medical judgment.** It describes groups of similar patients. It cannot tell what will happen to one specific person. A doctor should make decisions, and the number should be used only as one piece of information.
- **The data is from one earlier study.** The model was learned from this spreadsheet only. It has not been checked against other hospitals, other years, or other countries. Results can be worse for patients who differ from this group.
- **Only day-3 information is used.** Things recorded later were left out on purpose, including the length of stay, hospital costs, the average severity over days 3 to 25, and do-not-resuscitate (DNR) orders, which may be written after day 3. Those would have made the prediction look better than it really is.
- **Many lab values are often missing** (for example, glucose, urine output, and albumin were missing for about 35% to 55% of patients). The model fills in typical values for these and records that the value was missing. A patient with many missing values will get a less certain estimate.
- **Accuracy at the 50% cut-off is only moderate.** Many patients fall near the middle. Use the percentage, not just the yes or no.
- **Privacy.** The patient data is in this folder. Do not share the model with people outside the project without checking the rules for patient data.

## Files
- `predict.py`: the program that gives the percentages.
- `model.joblib`: the trained model it loads.
- `claim.json`: expected AUC (0.78) and accuracy (0.70) on new patients.
- `work/`: the scripts used for testing and training, and the list of important factors.
