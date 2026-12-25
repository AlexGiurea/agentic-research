# Six-month survival estimator: report

## What was built

A small program, `predict.py`, that gives each patient a percentage chance of being alive 6 months (182 days) after they enter the study. You give it a spreadsheet of new patients in the same layout as `patients.csv`, and it writes one number per patient between 0 and 1 (multiply by 100 for a percentage). Example:

    python3 predict.py new_patients.csv out.csv

The program learns from the 4,905 patients in `patients.csv`. It uses two methods at once and averages them: a simple, readable scoring formula (logistic regression) and a more flexible pattern-finder (gradient boosting). Averaging the two was slightly more accurate than either one alone. Running it takes about 5 seconds on one computer core.

## How good it is

I tested it by hiding part of the data from the program, then checking its guesses against what really happened:

| Test | Result |
|---|---|
| Five-fold cross-check on all patients | Accuracy 78%, AUC 0.85 |
| Hold back a random 20% (981 patients) | Accuracy 78%, AUC 0.85 |
| Always guessing "alive" | About 57% (the base rate in this data) |

- **Accuracy** is the share of patients called correctly when we say "alive" at 50% or more and "not alive" below 50%.
- **AUC** measures how well the percentages rank patients from more likely to less likely to be alive. 0.5 is a coin toss; 1.0 is perfect. 0.85 is good for this kind of prediction.
- **Calibration:** when the program says about 30%, about 38% of those patients were alive. It is slightly too pessimistic in the middle range, by roughly 5 to 8 points. At the very high and very low ends it is close.

## Which things matter most (in plain words)

The program's scoring formula shows which information pushes the chance of survival up or down. The strongest factors, most important first:

1. **Do-not-resuscitate (DNR) orders.** Patients who had a DNR order placed after admission had much lower chances. Patients with no DNR order had higher chances. Doctors usually place these orders when they expect a patient to die, so this is partly a sign of how sick the patient is, not a cause.
2. **Cancer that has spread (metastatic cancer).** Lowers the chance.
3. **Illness group (diagnosis).** Lung cancer, cancers that have spread, and multi-organ failure with cancer are linked to the lowest chances. COPD, heart failure and sepsis-related failure are in the middle or higher.
4. **APS score** (a severity score based on blood tests and vital signs on day 3). Higher severity lowers the chance.
5. **Coma score** (how awake the patient is). Lower awareness lowers the chance.
6. **Age.** Older patients have somewhat lower chances, but age matters less than the illness and severity measures.
7. **Daily-activity scores** (eating, washing, moving around). These showed only a small or unclear effect.

Sex, race, income and education had only small or unclear effects.

## What you should know before using it

- **This is an estimate, not a diagnosis.** Use it to support a conversation or to sort patients, not to make a decision about one person's care on its own.
- **The data is old.** The patients were in hospitals in the 1990s, and treatment has changed a lot since then. Results may be too pessimistic for patients treated today. This is the biggest risk. Checking the model on recent patients from your own hospital is the best next step.
- **Missing information lowers reliability.** Many fields are often blank in this data (for example, glucose, urine output and blood albumin are missing for about half of patients). The program handles blanks, but a patient with almost everything left empty gets a number that should not be trusted. One such test case came out at 3%, which is not a sensible answer for an unknown patient.
- **Some columns were deliberately left out.** Columns that were only known after admission, or that reveal the result (such as time to death, total hospital costs, and a 2-month follow-up status), are not used. This keeps the estimate fair for a new patient.
- **Accuracy may be lower on new patients from other places.** The numbers above come from patients in this one dataset.
- **Who the patients are:** all were very seriously ill adults in hospital. The model is not meant for people who are not in that situation.
