# The chance of being alive after six months

## The short answer

I built a tool that gives a percentage for each new patient: the chance of being alive six months (182 days) later. It learned from the 4,905 patients in your list.

- **It is useful but far from perfect.** If you turn its percentage into a yes or no at 50%, it is right for about **72 of 100** patients. Always guessing "alive" would be right for 52.
- **It is good at ranking.** Given one patient who lived and one who died, it gives the survivor the higher percentage about 80 times in 100.
- **The percentages can be taken at face value for groups.** When it says about 75%, about 74 in 100 such patients really lived.

**Please don't use it to decide anyone's care.** It says what happened to similar patients, not what will happen to one person.

## How I checked it

I hid one fifth of the patients, let the tool learn from the rest, and compared its percentages with what really happened to the hidden ones. I repeated this until every patient had been hidden once.

| The tool said | Patients | Average percentage given | Really alive after six months |
|---|---|---|---|
| 0-10% | 338 | 6% | 5% |
| 10-20% | 433 | 15% | 15% |
| 20-30% | 427 | 25% | 25% |
| 30-40% | 488 | 35% | 39% |
| 40-50% | 529 | 45% | 43% |
| 50-60% | 561 | 55% | 51% |
| 60-70% | 584 | 65% | 67% |
| 70-80% | 644 | 75% | 74% |
| 80-90% | 710 | 85% | 86% |
| 90-100% | 191 | 92% | 93% |

A result between 40% and 60% means "could go either way". Even at 85%, about 1 patient in 7 died.

It works equally well for men and women. It is weaker at telling patients apart within one illness, most of all heart failure. Its yes/no answers are least often right for lung cancer (67 of 100).

## What matters most

In order of how much the tool relies on each:

1. **Which illness, and whether there is cancer.** This matters most. Six months later, 73% of heart failure patients and 66% of patients with the lung disease COPD were alive. For lung cancer it was 36%, for organ failure with cancer 26%, and for coma 24%. When cancer had spread, 37% were alive, against 59% without cancer.
2. **How sick the body is overall** (the `aps` score, which combines several measurements). In the quarter with the lowest scores 65% were alive, in the quarter with the highest 28%.
3. **A "do not resuscitate" (DNR) order.** With one, about 22% were alive; without one, 58%. The order does not cause death. It is mostly given to people who are already very ill.
4. **Daily activities**, such as washing, dressing and eating. With no difficulties reported by a relative, 61% were alive; with three or more, 39%.
5. **Depth of coma.** With no coma 60% were alive, in the deepest group 14%.
6. **Age.** It matters less than you might expect: 59% alive up to age 50, 44% above 85. The illness counts for much more.

Days already spent in hospital and kidney tests help a little. Other blood tests, sex, education and income add almost nothing once the rest is known.

These are patterns, not causes. Changing one of these things would not necessarily change the outcome.

## How to use it

1. Make a copy of `patients.csv`, keep the first row (the column names), and replace the patients with your new ones, one per row. Save it as `new_patients.csv` in this same folder.
2. Leave anything you don't know empty. `death` and `d.time` should be empty for a new patient; the tool ignores them anyway.
3. In this folder, run: `python3 predict.py new_patients.csv out.csv`
4. Open `out.csv`. It has one number per patient, in the same order. 0.75 means 75%.

You may need someone comfortable with computers to help with step 3 the first time. Keep `predict.py`, `train.py`, `feats.py` and `model.joblib` together, because the tool needs all four.

## Before you rely on it

- **The patients are from the early 1990s.** The notes mention a check of deaths up to December 1994. Care has improved since, so the percentages may well be wrong for patients today. It needs testing on recent patients first.
- **It is only for very ill hospital patients** with the eight illnesses in your list, using measurements from about the third day of the study. It does not suit healthy people or other illnesses.
- **More empty cells mean a less certain answer.** With about 15 in 100 cells removed, a near-identical version was right for about 71 of 100. A completely empty row just gets about 52%, which tells you nothing. Illness, `aps`, DNR, daily activities and coma score are the most important to fill in.
- **DNR depends on choices** made by patients, families and doctors, and those habits differ between hospitals. A low percentage must not become a reason to give less care.
- **I left race out on purpose.** Including it made no real difference.

## For a technical reader

Average (in log-odds) of a regularised logistic regression and three LightGBM models, trained with an extra copy of the data with 10% of cells blanked. The outcome is `d.time > 182`; nobody was censored before day 344. Five-fold cross-validation: AUC 0.805 (95% interval 0.793-0.817), accuracy 0.725, Brier score 0.180. I compared several model types on the same data, so `claim.json` is set slightly lower: AUC 0.803, accuracy 0.723. `python3 train.py` rebuilds the model and repeats the test.
