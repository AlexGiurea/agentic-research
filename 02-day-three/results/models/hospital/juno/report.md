# Six-month survival prediction (day 3)

## What I built
`predict.py` gives each patient a chance (0 to 1) of being alive 182 days after arrival. It uses only what is known by day 3. The model is a logistic regression (a standard, transparent statistical model) with its numbers saved in `model.json`. Run it as:

    python3 predict.py new_patients.csv out.csv

It outputs one column, `p_alive_6m`, one row per patient, in the same order. It takes under a second for 300 patients, handles empty cells, and treats every patient on their own.

## What "alive at 6 months" means here
- Death within 182 days of arrival (day 1) counts as not alive. Everyone else counts as alive. Every patient in the file has a known outcome: the file's last-contact dates are all at least 200 days after arrival for living patients, so nobody is lost to follow-up.
- About half the patients (49.7%) died within 6 months.

## What the model uses, and what I left out
Used (all known by day 3): age, sex, how they arrived, main reason for the stay, living situation, walking before the stay, long-term illnesses, medicines, earlier stays, pulse/breathing/blood pressure on day 1 and day 3, oxygen, confusion, fever days, lactate, kidney function, albumin, haemoglobin, CRP, troponin, falls, weight, and nutrition score.

Left out on purpose, because they describe the whole stay or the outcome:
- where the patient went after the stay, the end date, death date and the last contact date (these reveal the answer);
- total cost, number of ward moves, total antibiotic days, average nursing hours (only known at the end);
- the highest lactate and the last mobility score (recorded during the stay, not by day 3).

The palliative care team and feeding tube columns are only used if they happened by day 3. In the data, about two-thirds of palliative care referrals (68%) and well over half of feeding tubes (58%) happen after day 3, so the raw columns would have leaked future information.

## How good it is
I trained on patients who arrived in 2021 and 2022 and tested on the 2,029 who arrived from 2023 onward. The model had never seen those patients.

| Measure | Result |
|---|---|
| Ranking ability (AUC, 1.0 is perfect, 0.5 is a coin toss) | 0.82 |
| Correct at a 50% cut-off | 74% |
| Average predicted vs actual death rate | 49% vs 51% |

The predicted chances match what happened: in each tenth of patients, the average prediction is close to the real rate (for example, in the group the model rated highest risk, the predicted death rate was 95% and the actual rate was 96%; in the lowest-risk group, 7% predicted and 8% actual).

Subgroups were similar: AUC 0.84 for women and 0.82 for men; 0.82 for patients aged 80 and over and 0.81 for younger patients.

For comparison, a more complex gradient-boosted model scored slightly lower (AUC about 0.81), so I used the simpler one.

## What you should know before using it
1. **It is a guide for groups, not a verdict on one person.** A 74% correct rate means roughly one in four individual predictions will be wrong. It should not be the only input to any decision about treatment, care or end-of-life planning.
2. **The data is from one hospital's records (about 6,000 patients, arrivals 2021 to early 2024).** It may not carry over to other hospitals, other years, or a different mix of patients. Check it on a recent sample before relying on it, and re-check it regularly.
3. **Only 44 patients arrived in 2024, and none after that.** The model has not been tested on recent patients.
4. **Some dates in the file look wrong.** 85 rows have a "last contact" date after today (25 December 2026). I did not use those dates in the model, but the data should be checked at the source.
5. **Some measurements are often missing**, for example lactate (28%), albumin (23%) and nutrition score (25%). The model handles this by noting when a value was missing, but predictions are less certain when many values are missing.
6. **The nutrition score's timing is not recorded.** The file says it is the first entry, so I assumed it was taken early. If it was not taken by day 3, it should be removed from `predict.py`.
7. **The risk of death appears to be high across the board** (about half), which is unusual for a general hospital population. Check the population this file came from before comparing results to other settings.
8. Predicted chances are only as good as the data entered. Missing or wrong values on new patients will reduce accuracy.

## Files
- `predict.py`: the prediction script (uses `model.json` in the same folder).
- `model.json`: the trained model numbers (trained on all 6,000 patients).
- `claim.json`: expected AUC 0.82 and accuracy 0.74, from the held-out test.
- `work/`: the training and checking scripts and their results, for reference.
