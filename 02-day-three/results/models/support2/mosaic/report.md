# Chance of being alive after six months

## What was built
`predict.py` gives each patient a number between 0 and 1: the estimated chance they are still alive 182 days after the start of the study. You run it on a spreadsheet of new patients in the same layout as `patients.csv`, and it writes one column, `p_alive_6m`, in the same row order. Any cell can be left empty. The result for each patient depends only on that patient's row.

The prediction averages two models: a simple statistical model (logistic regression) and a pattern-finding model (LightGBM). Both were trained on all 4,905 patients in `patients.csv`. The fitted models are saved in `model.joblib` in this folder.

How to run it:

    python3 predict.py new_patients.csv out.csv

It takes about a second for hundreds of patients.

## How good it is
- About half of the patients (52%) were alive at 182 days. The model is tested on patients it did not learn from.
- Ranking ability (AUC): about 0.81 on a held-out 20% of patients, and 0.81 on average across 5-fold cross-checking. An AUC of 0.5 is a coin toss and 1.0 is perfect.
- Accuracy when the cut-off is 50% (predict "alive" if the chance is 50% or more): about 73% on the held-out patients, and 73% across the cross-checks.
- Calibration: the percentages mean what they say. Among patients given 10-20%, about 11% were alive. Among those given 80-100%, about 88% were alive. Among those given 40-60%, about 50% were alive.
- Accuracy varies by disease group. It is lowest for colon cancer (about 69%) and lung cancer (about 69%), and highest for coma patients (about 76%).

In plain terms: the model is useful for sorting patients from more to less likely to survive, and its percentages can be taken at face value for this kind of patient. It is not a precise prediction for any single person. About one patient in four will be placed on the wrong side of 50%.

## Which things matter most
These are the strongest signals, roughly in order of importance. "Higher" means a higher value in that column.
1. **APS III score** (an overall illness severity score): higher means less likely to survive. This is the strongest single signal.
2. **Metastatic cancer** (cancer has spread): strongly linked to not surviving six months.
3. **Coma score** (`scoma`): higher means less likely to survive.
4. **Age**: older patients are less likely to survive.
5. **DNR orders** (do-not-resuscitate): patients with a DNR order were less likely to survive. This link is probably because doctors tend to write these orders for patients they expect to die, not because the order itself causes death.
6. **Disease group**: cirrhosis and lung cancer are linked to lower survival. Sepsis, COPD and heart failure are linked to higher survival than the other groups, once the other factors are accounted for. Coma and cancer that has spread are linked to lower survival too.
7. **Lab values and vital signs** (blood pressure, sodium, white blood cell count, albumin, creatinine and others): smaller effects, several close to zero, but they add information.

## Things to know before using it
- **Old data.** The patients come from a study of seriously ill hospital patients in the United States, around 1989 to 1994. Treatment has changed since then, so the percentages may be off for patients today. Check the model on recent patients before relying on it.
- **Not a decision tool on its own.** Use it to support a conversation, not to decide care or to tell a family a number for one person.
- **Lots of missing values.** Some lab tests are missing for a quarter to more than half of the patients. The model handles this, but missing values carry some information of their own. Fill in as much as you can for better results.
- **Associations, not causes.** The model finds links. It does not show that changing a factor would change the outcome.
- **Input must match the layout.** Use the same column names and the same category spellings as `patients.csv` (for example `dzgroup` values such as `CHF` or `Lung Cancer`). Unknown categories are treated as missing.
- **Outcome columns are ignored.** If `death` or `d.time` appear in a new file, they are dropped and never used.

## Files
- `predict.py`: the prediction tool.
- `model.joblib`: the saved models it uses.
- `claim.json`: the expected performance on new patients.
- `scratch/`: the training and comparison scripts, the logs, and the saved results used in this report.
