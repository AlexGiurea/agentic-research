# 30-day return to hospital: prediction tool for diabetes patients

## What I built

A tool that gives each hospital stay a chance (between 0 and 1) that the patient comes back to hospital within 30 days of going home.

- To run it: `python3 predict.py new_patients.csv out.csv`. It writes one column, `p_back_30d`, with one row per patient in the same order as the input.
- The new patients file uses the same columns as `patients.csv`. Empty cells are fine.
- It uses a gradient-boosted decision tree model (LightGBM), saved as `model.txt`, with the category lists in `vocab.json`. Each row is scored on its own.
- It runs in about 2 seconds for 500 patients on one CPU core.

What goes into the prediction: age, sex, race, the number of days in hospital, lab tests, procedures and medicines given, how many hospital visits the patient had in the year before, the diagnosis codes, the diabetes medicines and whether they were changed, the blood sugar and A1C test results, how the patient was admitted, where they were discharged to, and the payer. Only information recorded during the stay or before it is used. Nothing from after discharge is used.

Who the tool is for: the tool scores stays that end with the patient going home (or to a place where they could later return). I left out the 1,205 stays where the patient died and the 561 stays that ended in hospice, because those patients are not going home and can't be readmitted in the usual sense. The tool still gives a number for those rows if they appear in a file, but that number should not be used.

## How good it is

I tested the model on patients it had not seen during training. I split the data into five parts. Each part was tested with a model trained on the other four. Patients with more than one stay were kept in the same part, so the model was never tested on a patient it had already seen.

Results on the 71,434 stays used (11.2% were back in hospital within 30 days):

| Measure | Result | What it means |
|---|---|---|
| AUC (ranking ability) | 0.68 (folds range 0.67 to 0.68) | 0.5 is a coin toss and 1.0 is perfect. This is a weak-to-modest ability to rank patients by risk. |
| Accuracy at a 50% cut-off | 0.888 | Almost the same as predicting "no return" for everyone, which scores 0.888. |
| Top 10% of predicted risk | Captures 24% of the patients who came back | Better than picking at random (10%), but far from catching most of them. |
| Calibration | Good | Among patients given about 28% risk, 27% came back. Among patients given about 4%, about 4% came back. The percentages can be trusted as rough guides. |

Simpler model for comparison: logistic regression reached an AUC of 0.64, so the tree model is better.

## What you should know before using it

1. **Accuracy is the wrong measure here.** Only about 1 patient in 9 comes back within 30 days. A tool that always says "no" is right about 89% of the time. The honest question is whether the ranking helps you decide who gets extra follow-up. The top 10% list catches about a quarter of returns, which may or may not be worth the effort. That is for you to judge.
2. **Use the percentages as rough guides, not certainties.** Most patients will get a low number, and many who come back will have had a low number.
3. **This is a historical dataset from US hospitals.** It covers diabetes stays only. It does not say which hospital, what year, or whether the readmission happened at a different hospital. Your own patients may differ in age, care, or how returns are recorded. Check the tool on your own data before relying on it, ideally by comparing its predictions with what actually happened over a recent period.
4. **Missing information is common.** Weight is missing for about 97% of stays, payer for about 40%, the medical specialty for about half, and race for about 2%. The tool handles blanks, but the predictions are less reliable when much is missing.
5. **It does not explain why.** It gives a number, not reasons for a particular patient. Clinical staff should not use it to decide on their own whether someone is discharged.
6. **Do not use it for patients who died or went to hospice.** It was not built for them.
7. **Bias.** The data is not checked for fairness across groups. Before any real use, check whether the tool works about equally well for different ages, sexes and races in your population.
8. **The number is only as good as the data it learned from.** Any change in how patients are treated or how data is recorded can make it less accurate over time.

## Files in this folder

- `predict.py` - the prediction tool.
- `model.txt`, `vocab.json` - the saved model it uses. Both must stay in this folder.
- `train.py` - the script that trained the model and produced the test results above. Not needed to make predictions.
- `claim.json` - the expected results on new patients: AUC 0.676, accuracy 0.888.
