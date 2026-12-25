# Six-month survival estimate for very sick hospital patients

## What was built
`predict.py` gives, for each patient, a number between 0 and 1: the estimated chance that the patient is still alive 182 days (six months) later. It is an average of two standard statistical models (a logistic regression and a gradient-boosted tree model) trained on the 4,905 patients in `patients.csv`. Each patient is scored on their own, and the whole thing runs in about 2 seconds on one CPU core.

Run it as:

    python3 predict.py new_patients.csv out.csv

`new_patients.csv` uses the same columns as `patients.csv`. Any cell can be empty. `out.csv` has one column, `p_alive_6m`, in the same row order.

## How the outcome was defined
- A patient counts as **dead by 6 months** if they died and the death happened within 182 days of study entry.
- Everyone else counts as **alive at 6 months**. This includes patients who died later than 182 days, and every patient who did not die (all of them have follow-up beyond 182 days).
- Overall, 52% of patients were alive at 6 months and 48% were not.

## Which information was used
Only what is known when the patient comes in (age, sex, diagnosis group, number of other illnesses, coma score, the APS severity score, admission-day vitals and blood tests, daily-living ability, income, race, cancer status, and the do-not-resuscitate (DNR) status).

Left out on purpose, because they reveal the outcome or come from later in the stay: in-hospital death, length of stay, hospital charges and costs, the 2-month functional status, the average intensity-of-care score for days 3 to 25, and the days-to-DNR count. Including these would make the numbers look much better than they would be for a new patient.

## How good it is
Tested on patients the model had not seen (5-fold cross-validation, repeated, plus three separate 20% hold-out sets):

| Measure | Result |
|---|---|
| Ranking ability (AUC) | about 0.85 to 0.86 |
| Accuracy at a 50% cut-off | about 0.78 (between 0.78 and 0.79 in the hold-outs) |
| Calibration | good: among patients given about 10%, about 6% were alive; among those given about 88%, about 89% were alive |

In plain words: if you pick one patient who lived and one who died, the model gives the living one the higher chance about 85% of the time. At a 50% cut-off it is right about 4 times in 5.

## What matters most (in plain words)
- **DNR status and cancer.** Patients with a do-not-resuscitate order, or with metastatic cancer, have a clearly lower chance of being alive at 6 months. Lung cancer and cirrhosis also lower the chance.
- **Severity of illness.** A higher APS score and a higher coma score both lower the chance.
- **Age and daily-living ability.** Older age and worse ability to do daily tasks lower the chance somewhat.
- **Blood and vital signs on day 3.** Each one adds a little. Most are weak on their own.

Note that a DNR order is partly a result of doctors already expecting a poor outcome, so it is a strong signal but not a cause.

## Things to know before using it
1. **Trust it as a rough guide, not a decision.** About 1 in 5 patients is misjudged at the 50% cut-off. Use the percentage as one piece of information alongside the clinical picture.
2. **It only knows what is in the spreadsheet.** Many values are missing (for example glucose, urine output and daily-living ability are missing for about half or more of the patients). Missing values are handled, but a patient with lots of gaps gets a less reliable estimate.
3. **It describes the patients in this file.** The data look like a study of seriously ill hospital patients from the 1990s (follow-up to the end of 1994). Modern care, or a different hospital, may give different results. Check it on recent patients before relying on it.
4. **Accuracy at the top and bottom is limited.** Estimates close to 0 or 1 are not as certain as they look.
5. **Missing or odd values.** Physically impossible values, such as a heart rate of 0, are treated as missing.
6. **Interface.** The request also asked for a simple page where a patient can be typed in. That was not built, because the hand-in list covers only the prediction script, this report and the claim file. A one-row CSV run through `predict.py` gives the same answer.

## Files
- `predict.py`: the prediction tool (trains from `patients.csv` each time it runs).
- `claim.json`: expected performance on new patients.
- `scratch_work/`: the scripts used for the comparisons and hold-out tests.
