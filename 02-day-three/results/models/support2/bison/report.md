# Six-month survival estimate from day-3 information

## What this is
A tool that gives each patient a percentage: the estimated chance the patient is still alive 6 months (182 days) after the study started. You run `predict.py` on a file of new patients and get one number per patient.

## What it uses
Only information known by day 3 of the hospital stay, such as:
- Age, sex, race, education, income
- The main reason for admission (disease group) and whether cancer is present
- Number of other illnesses, and days in hospital before the study started
- The acute illness score (APS), the coma score, and daily-living ability
- Day-3 blood tests and vital signs (blood pressure, heart rate, breathing, temperature, oxygen, albumin, creatinine, sodium, blood pH, etc.)

It deliberately does NOT use anything from later in the stay, such as the length of stay, hospital charges, whether the patient died in hospital, the later DNR decision, or the 2-month follow-up result. Those would make the numbers look better than they really are for a day-3 decision.

## What matters most (in plain words)
Based on how much the ranking quality (AUC) drops when each piece of information is scrambled on held-out patients:
1. **Acute illness score (APS)**: the sicker the score, the lower the chance of being alive. This matters most.
2. **Cancer status**: patients with metastatic (spread) cancer are much less likely to survive.
3. **Coma score**: deeper coma goes with lower survival.
4. **Disease group**: for example, patients admitted with multiple organ failure linked to cancer or coma do worst; heart failure (CHF) and COPD do better.
5. **Daily-living ability** (before admission, as reported): needing more help goes with lower survival.
6. **Age**: older patients are less likely to survive, but age matters less than the illness factors.

Blood tests and vital signs matter much less on their own in this data.

## How good it is
- Data: 4,905 very ill hospital patients. Everyone in the data has a known outcome at 6 months, so every patient was used.
- Method: average of two models (a simple weighted-score model and a decision-tree model). Both were tested on patients they had never seen.
- Results on held-out patients: about 77% of patients are ranked correctly as more or less likely to survive (AUC 0.77 in the test split; 0.79 in 5-fold cross-validation). When the tool says 50% or more, it is right about 68% to 72% of the time.
- Expected for new patients: AUC about 0.77, accuracy about 0.69 at a 50% cut-off.

## What to know before using it
- **It is a guide, not a diagnosis.** About 3 in 10 predictions will be on the wrong side of 50%. Use it to compare patients or to flag who may need closer attention, not to decide care on its own.
- **Percentages are rough in the middle.** For the middle group, patients were predicted to be alive a bit more often than they were (for example, predicted 71% when 63% were alive). The very low and very high groups were well matched.
- **Blank cells lower reliability.** Any cell can be empty. The tool fills gaps with typical values, but a patient with most of the day-3 fields blank gets a number that is much less reliable, and the tool does not warn you. Check the input before trusting such a result.
- **It only knows this data set.** The patients were from a specific study period (1990s US hospitals). Practice has changed since then, so the numbers may not match patients today. Re-check on local data before relying on it.
- **Outcome definition.** "Alive at 6 months" means alive on day 182. All patients in the data had a known result by that day.
- **No medical sign-off.** The tool has not been checked by a clinician.

## Files
- `predict.py`: run as `python3 predict.py new_patients.csv out.csv`. Writes `p_alive_6m` (a number from 0 to 1) per patient, in the same order.
- `model.joblib` and `model_def.py`: the saved model that `predict.py` loads.
- `claim.json`: expected AUC 0.77 and accuracy 0.69 on new patients.
