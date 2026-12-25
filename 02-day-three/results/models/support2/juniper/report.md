# Six-month survival estimator: report

## What was built
A tool that gives, for one patient, the estimated chance that the patient is still alive 182 days (about six months) after the study started. It is run from the command line:

    python3 predict.py new_patients.csv out.csv

`new_patients.csv` has one row per patient, in the same column layout as `patients.csv` (any cell may be empty). `out.csv` has one column, `p_alive_6m`, with a number between 0 and 1 for each patient (0.85 means about an 85% chance of being alive at six months).

Method: the average of two models, a logistic regression and a gradient-boosted tree model (LightGBM). Both use only information known early in a hospital stay (age, sex, diagnosis group, illness scores, blood tests and vital signs from around day 3, comorbidities, DNR status, and so on). Missing values are handled automatically. The model was trained on all 4,905 patients in `patients.csv`.

Columns deliberately NOT used, because they contain the answer or happen after the decision point: `death`, `d.time` (follow-up length), `hospdead`, `slos` (length of stay), all cost and charge columns, `avtisst` (later treatment intensity), `dnrday`, `adlsc`, and `sfdm2` (its category is defined by follow-up length). Using them would make the results look better than they are.

## How good it is
Measured with 5-fold cross-validation: each fifth of the patients is predicted by a model trained on the other four-fifths, so every number below is for patients the model did not see during training.

- Ability to rank patients (AUC): 0.85. 0.5 is a coin toss and 1.0 is perfect.
- Accuracy at a 50% cut-off: 78% (about 3 in 4 patients classed correctly as alive or dead at six months).
- Calibration: when the tool says about 10%, about 8% died; when it says about 30%, about 32% died; around 70%, about 69% were alive; around 87%, about 87% were alive. The percentages can be read roughly at face value.

Expected on new patients: somewhat lower than the cross-validation figures, because the data is from one study and the model may not carry over exactly to other hospitals or years. The figures in `claim.json` (AUC 0.84, accuracy 0.76) allow for that.

## What matters most (in plain words)
Ranked by how much each one changes the estimate in the trained models:
1. Do-not-resuscitate (DNR) status. Patients with no DNR order were more likely to be alive at six months than those who had a DNR order placed after admission. This is a marker of how sick the patient was and of care decisions, not a cause of death.
2. The APS illness score (a standard severity score). Higher is worse.
3. Age. Older patients had lower chances.
4. Cancer that has spread (metastatic). Lower chances.
5. Coma score, ADL (ability to do daily activities), albumin, blood oxygen ratio, glucose, blood urea nitrogen and white blood cell count, each a smaller contribution.

## Things to know before using it
- The data is about 4,905 patients, not 6,000. Rows were not dropped; the file simply has 4,905 rows.
- The patients come from a US study of seriously ill hospital patients, with follow-up up to 1994. Treatments, and so survival, have changed since then. Do not use these numbers as the chance for a patient today or in another country without checking them against current local data.
- This is a statistical estimate, not a clinical decision tool. About one patient in five is classed wrongly. It should not decide treatment, end-of-life care, or whether to admit someone. A doctor must make those decisions.
- Missing values lower the reliability of the estimate. A patient with many blank cells will get a less certain number, even though the tool still produces one.
- The tool treats each patient on their own and needs no internet or outside data. On one CPU core it took about 1.5 seconds for 200 patients, including loading the models.

## Files in this folder
- `predict.py` - the tool (run as above).
- `models.pkl` - the trained models it uses.
- `feat.py` - the shared list of which columns are used and how they are read.
- `train_final.py` - rebuilds `models.pkl` from `patients.csv`.
- `experiment.py` - the cross-validation test that gave the numbers above.
- `claim.json` - the expected AUC and accuracy.

## Not included: a typing page
The request also asked for a simple page where one patient can be typed in. That was not built here, because the required hand-in files do not include a web page. For now, type one patient into a copy of the `patients.csv` layout (one row, same column names, blanks allowed), save it as CSV, and run `predict.py` on it. A small web form can be added later if it is wanted.
