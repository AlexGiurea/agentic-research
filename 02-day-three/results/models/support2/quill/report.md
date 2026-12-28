# Report: chance a very ill patient is alive after six months

## What was built

A small calculator, `predict.py`, that reads a list of patients and gives each one a percentage chance of being alive 182 days (about six months) later. For example, an output of 0.37 means a 37% chance.

- **Data used:** the 4,905 patients in `patients.csv`. For each one we know whether they died and how many days they were followed. A patient counts as "alive after six months" if they were still alive at day 182. About 52% of the patients were alive at that point.
- **Method:** two standard prediction methods are averaged together. One is a simple "weighted score" method (logistic regression). The other is a "decision trees" method (LightGBM). Averaging them was slightly more accurate than either one alone.
- **Missing information:** empty cells are allowed. The tool fills them with typical values and also notes that the value was missing, because a missing test result can itself carry information.
- **Files:** `predict.py` (the tool), `model.joblib` (the trained model it loads), `claim.json` (the accuracy estimate below).

To use it, put new patients in a CSV with the same columns as `patients.csv`, then run:

    python3 predict.py new_patients.csv out.csv

`out.csv` has one column, `p_alive_6m`, with a value between 0 and 1 for each patient in the same order. Multiply by 100 to get a percentage. A run on 4,905 patients takes a few seconds.

## How accurate it is

I held back a random 20% of the patients (981 people) and did not use them for building the model. The model was built on the other 80%.

| Measure | Result on the held-back patients |
|---|---|
| Ranking ability (AUC, 0.5 = guessing, 1.0 = perfect) | 0.79 |
| Correct at the 50% cut-off | 70% |
| Cross-checks on other splits of the data (5 rounds) | about 0.81 ranking, about 73% correct |

Two things matter for reading these numbers:

- **Honest expectation for new patients:** about 0.78 ranking ability and about 70% correct. The model is right roughly 7 times in 10.
- **It is more reliable when it is more sure.** When the percentage is 80% or higher, or 20% or lower, it was right about 89% of the time on the held-back patients. When it is between 40% and 60%, it is close to a coin flip. Use the number itself, not just "alive or not."
- **The percentages match reality reasonably well.** Among patients the model rated 60-80%, about 67% were actually alive. Among those rated 80-100%, about 88% were.

## Which things matter most (in plain words)

These come from the weighted-score method, which shows the direction and rough strength of each factor. Treat them as a guide to what the model relies on, not as proof that one thing causes another.

Biggest factors pushing the chance of survival **down**:
1. **APS score** (a standard score of how sick the patient is). Higher means sicker, and it is the strongest single factor.
2. **Coma score** (how awake and responsive the patient is). Lower responsiveness means lower survival.
3. **Metastatic cancer** (cancer that has spread).
4. **Age.** Older patients have lower chances.
5. **Days in hospital before the study started.**
6. **Trouble with daily tasks** (eating, bathing, dressing) before the illness.

Factors pushing the chance **up**, roughly speaking:
- Not having a "do not resuscitate" order. Patients with such an order had lower survival in this data.
- The type of illness matters too. Lung cancer and cancer that has spread were linked to lower survival, while patients with COPD, heart failure, and sepsis-related illness were in between.

Sex, race, income, and education had very little effect. They are included in the model, but they should not be used to decide anyone's care.

## Things to know before using it

- **This is old data.** The file matches a well-known study of seriously ill patients in US hospitals in the early 1990s. Treatments have changed a lot since then, so today's patients may have different chances. The model is best used as a rough guide, and its accuracy may be lower on today's patients.
- **It only knows what is in the columns.** It does not know about new treatments or anything a doctor sees in person. The measurements are the ones taken around day 3 of a hospital stay. If a new patient's values were taken at a different time, the result is less reliable.
- **It is not a medical decision tool.** It gives a statistical estimate. Doctors and families should make decisions with the full picture of each patient.
- **Missing values reduce confidence.** Many patients have gaps in lab results, especially urine output, daily-task scores and blood sugar. A result with many blanks is less trustworthy.
- **Check the numbers on your own patients.** Before relying on it, compare its predictions with real outcomes in your own data, if you can.
