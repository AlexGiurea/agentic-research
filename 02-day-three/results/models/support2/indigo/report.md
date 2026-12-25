# Chance of being alive after six months

## In short
I built a tool that reads a patient's details as known on day 3 and gives the chance that they are alive six months (182 days) later. It is **useful but far from certain**: on patients it had not seen, it was right about **73 times out of 100**. Always guessing "alive" would be right 52 times out of 100.

Please use it as one piece of information, never as the only basis for a decision about someone's care.

## How good is it?
I tested it by hiding part of your 4,905 patients, building the tool on the rest, and checking its answers on the hidden ones. I repeated this until every patient had been hidden.

| Question | Result |
|---|---|
| How often is it right, if above 50% counts as "alive"? | about 73% |
| Shown one patient who lived and one who died, how often does it give the higher chance to the one who lived? (called "AUC"; a coin flip is 50%) | about 80% |

**The percentages can be taken at face value for groups of patients.** This is what happened to the hidden patients:

| The tool said | Average chance given | Actually alive after six months |
|---|---|---|
| 10-20% | 15% | 13% |
| 30-40% | 35% | 36% |
| 50-60% | 55% | 55% |
| 70-80% | 75% | 74% |
| 80-90% | 85% | 88% |

A 75% chance means that out of 100 similar patients, about 75 lived and 25 did not. It cannot tell you which ones. Answers between about 40% and 60% mean "it could go either way".

It is least often right for lung cancer (about 67 in 100). It is weakest at telling patients apart in heart failure and in organ failure with cancer.

## What matters most
From most to least important to the tool:

1. **How sick the body is overall on day 3** (the "aps" score, which combines vital signs and blood tests). With a low score (25 or less), 65% were alive after six months. With a very high score (above 75), 14% were.
2. **The main illness.** Heart failure 73% alive, COPD (lung disease) 66%, severe infection or organ failure 54%, cirrhosis (liver disease) 53%, colon cancer 52%, lung cancer 36%, organ failure with cancer 26%, coma 24%.
3. **A "do not resuscitate" order written by day 3.** With one, 22% were alive; without one, 58%. The order does not cause this. It is mostly written for patients who are already doing badly.
4. **How much daily help the person needs**, such as with washing and dressing. Needing no help: 63% alive. Needing help with five or more things: 37%.
5. **Cancer.** No cancer 59% alive, cancer 42%, cancer that has spread 37%.
6. **How deep a coma is.** Fully awake 60% alive, deepest coma levels 14%.
7. **Age.** It matters, but less than many people expect: 61% alive up to age 45, 46% at ages 75-85. How ill someone is counts for more than how old they are.
8. **Days already in hospital** before joining the study. More days, lower chance.

Kidney tests, blood pressure and pulse add a little. Sex, other illnesses and the remaining tests add almost nothing on top of these. These are patterns, not causes: changing one of these things would not necessarily change the outcome.

## What you should know before using it
- **Some columns are deliberately ignored** because they are only known after day 3: death, hospital death, length of stay, days of follow-up, all costs and charges, the average treatment score (days 3-25), and the two-month follow-up result. Using them would make the test look better, but the tool would fail on a real day-3 patient. A "do not resuscitate" order counts only if it was written by day 3.
- **Race, income and education are not used.** I tried them and they did not improve the answers.
- **Empty cells are fine, but more information is better.** With about a third of the cells blank at random, it was right about 70 times out of 100. A completely empty row still gets a number, but it means nothing.
- **Impossible readings**, such as a pulse of 0, are treated as "not known".
- **Your patients are from around 1994 or earlier**, and all were seriously ill and lived at least three days. Care has changed since then. For patients today, at another hospital, or with other illnesses, the percentages could be wrong. Have it checked on recent patients, with a doctor involved, before anyone relies on it.

## How to use it
1. Put the new patients in a spreadsheet with the same column names as yours, one per row. Leave unknown cells empty. Save it as `new_patients.csv` in this folder.
2. Ask someone comfortable with computers to run this in the folder: `python3 predict.py new_patients.csv out.csv`
3. Open `out.csv`. It has one number per patient, in the same order: 0.72 means a 72% chance of being alive after six months.

Keep `predict.py`, `model.py`, `features.py` and `model.pkl` together, because the tool needs all four. `train.py` is only for rebuilding it. The tool averages three standard prediction methods, which did slightly better together than any one alone.
