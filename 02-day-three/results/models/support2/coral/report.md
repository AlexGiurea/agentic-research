# Six-month survival estimate: report

## What was built
A tool that gives each patient a percentage chance of being alive 182 days (about six months) after the day 3 of their hospital stay. You run `predict.py` on a file of new patients and get one number per patient, between 0 and 1 (multiply by 100 for a percentage).

Model: a logistic regression (a standard, easy-to-explain statistical model), trained on all 4,905 patients in the spreadsheet. Outcome: alive or dead at 182 days. About 52% of patients were alive at that point. Every patient in the file has a known outcome at 182 days, so no one had to be dropped for lost follow-up.

## Only what is known by day 3
The tool uses only information available by day 3 of the stay: age, sex, diagnosis group, number of other illnesses, education, income, race, coma score, the APS severity score, days in hospital before the study started, and the day 3 measurements (blood pressure, heart rate, lab results, urine output, and so on). Some columns were left out on purpose because they are not known by day 3:
- outcomes and dates (death, hospital death, length of stay, follow-up time);
- costs and charges;
- the average severity score over days 3 to 25;
- the 2-month follow-up functional status;
- DNR (do-not-resuscitate) orders and their timing, since the order can be placed after day 3. If you can confirm that a DNR order is always known by day 3, it could be added.

## How good it is
Tested on patients the model had not seen during training (5-fold cross-validation, i.e. 5 rounds where a fifth of the patients was held back):
- Accuracy at a 50% cut-off: about 72% (71.6%).
- AUC (how well it ranks patients from more to less likely to survive, 0.5 is a coin toss and 1.0 is perfect): about 0.79.
- Calibration is good: among patients given about 10%, about 13% were alive; for about 30%, 31% were alive; for about 50%, 47%; for about 70%, 71%; for about 87%, 87%. So the percentages can be read as real chances, roughly.

I also tried gradient boosting (LightGBM and scikit-learn's version). They did no better (AUC 0.79), and the simpler model is easier to explain and check, so it is the one used.

## Can you trust it?
Partly. Use it as a rough guide to how serious a patient's condition is, to compare patients, or to support a conversation with the care team. Do not use it alone to make a decision about a specific patient. About 3 in 10 predictions will be on the wrong side of 50%, and the spread for any single patient is wide.

Things to know before using it:
- **The data is old.** It comes from a study of seriously ill hospital patients that ended in 1994. Treatments have changed since then, so the real chances today may differ. The model reflects the patients and care of that time.
- **Missing values hurt the estimate.** Many day 3 measurements are missing for some patients (for example, glucose, urine output and the ADL scores). The tool fills them with typical values and records that they were missing, but the estimate is less reliable when many key values are blank. A patient with almost everything blank gets an extreme number (near 0%), which is not meaningful. Do not use the output when the main severity measures (coma score, APS score, age, blood pressure, heart rate) are missing.
- **Only patients similar to the study group.** The data covers the kinds of patients in the file (for example, sepsis, lung cancer, heart failure, COPD, cirrhosis, coma). Results for other kinds of patients are not tested.
- **The model does not know about new treatments** or anything not recorded in the spreadsheet.

## What matters most (in plain words)
Ranked by the size of the effect in the model. Details are in `coefficients.csv`.
1. **APS severity score** (higher score means lower chance of being alive).
2. **Coma score** (higher means lower chance).
3. **Age** (older means lower chance).
4. **Cancer that has spread (metastatic)** means lower chance; **no cancer** means a higher chance.
5. **Diagnosis group** matters: some groups, such as sepsis with organ failure, carry more risk than others.
6. **Days in hospital before the study started** (more days means lower chance) and **ability to do daily activities** (ADL scores) also contribute.

## Files
- `predict.py`: run `python3 predict.py new_patients.csv out.csv`. It writes one column, `p_alive_6m`, in the same order as the input.
- `model.pkl`: the saved trained model. `features.py` lists the columns used.
- `train.py`: retrains the model from `patients.csv`.
- `coefficients.csv`: the size and direction of each factor in the model.
- `claim.json`: expected accuracy (0.71) and AUC (0.79) on new patients, a little lower than the test results to allow for the differences noted above.
