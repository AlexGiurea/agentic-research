# Six-month survival estimate: report

## What was built
A tool that gives a chance (a percentage) that a patient is still alive 6 months (182 days) after entering the study. You give it one row per patient in the same layout as the spreadsheet, and it writes one number per patient between 0% and 100%.

- Run it with: `python3 predict.py new_patients.csv out.csv`
- The output file has one column, `p_alive_6m`, in the same order as your input rows.
- It works on its own from this folder. Empty cells are fine.
- It takes a few seconds for a whole file, so the 60-second limit is not a concern.

The method is a logistic regression: a standard, well-understood statistical model that adds up weighted information from each patient detail. It was chosen because it scored as well as the alternative (a gradient-boosted tree model, LightGBM) and is easier to explain. The two were also blended, but the blend was not clearly better, so it was not used.

## How good it is
Tested on patients the model had not seen, using 5-fold cross-validation (the data is split into 5 parts, each part is predicted by a model trained on the other 4):

- **Accuracy at a 50% cut-off: about 77%** (77% of patients were put on the correct side of 50%). Repeated with other random splits, it stayed between 77.4% and 77.6%.
- **AUC (ranking quality): about 0.85.** This means if you pick one patient who survived and one who did not, the tool gives the survivor the higher chance about 85% of the time. 0.5 would be guessing; 1.0 would be perfect.
- Brier score (average squared error of the percentages, lower is better): about 0.156. This was not checked in depth, so the exact calibration (whether a "70%" really means about 70 out of 100) is not verified.

## What matters most (in plain words)
Based on how much the accuracy drops when each detail is scrambled:

1. **APS score (a severity score for how sick the patient is).** Higher score means lower chance of being alive at 6 months. This is the strongest single factor.
2. **Do-not-resuscitate (DNR) order.** Patients with no DNR order had a higher predicted chance. Patients with a DNR order, especially one placed after admission, had a lower chance. A DNR order usually reflects how sick someone already is, so it is a sign of severity rather than the cause of death.
3. **Coma score (scoma).** Lower coma scores (more impaired consciousness) mean lower chance.
4. **Cancer that has spread (metastatic cancer).** Lowers the chance.
5. **Age, number of days in hospital before study entry, and the type of illness** also count, with older age and longer prior stays lowering the chance a little.

Things that did not help much: race, sex, and income had only small effects.

## What you should know before using it
- **Data source and age.** The data comes from a US study of seriously ill hospital patients from the early 1990s. Treatments and survival have changed since then, so the numbers may be too pessimistic or optimistic for patients today.
- **Only one hospital-type study was used.** It has not been tested on any other group of patients or any other hospital. Accuracy on a different population could be lower.
- **Not a medical decision tool.** It gives a statistical estimate from past patients. It cannot see the full picture a doctor sees, and it should not be the only basis for care, treatment or end-of-life decisions.
- **Some details were left out on purpose.** Hospital costs, length of stay, the 2-month follow-up status, and a few later measurements were removed because they are only known after the outcome happens. Using them would make the tool look better than it really is.
- **Missing values are handled automatically** (filled with typical values), so partial information still gives an answer, but it will be less reliable with many blanks. Blood test values such as albumin, bilirubin, glucose, and urine output are often missing and have the most uncertainty.
- **Patients with no clear 6-month outcome.** Every patient in the spreadsheet had a known outcome at 6 months, so none were dropped. For new patients who left the study early, the tool cannot know their outcome; it simply gives a prediction.
- **Trust level.** Accuracy around 77% and AUC around 0.85 is decent for a simple model on this kind of data. It is useful for ranking patients by risk, but a single percentage for one person should be read as a rough estimate, not a fact.

## Files in this folder
- `predict.py`: the tool you run.
- `common.py`: shared rules for which details are used.
- `train.py`: rebuilds the model from `patients.csv`.
- `model.joblib`: the saved trained model.
- `importance.csv`: how much each detail matters.
- `claim.json`: the expected accuracy and AUC.
