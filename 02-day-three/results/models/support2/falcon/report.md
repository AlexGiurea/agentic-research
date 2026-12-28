# Six-month survival tool

**It is useful for sorting patients into higher and lower chances, but it is not reliable enough to decide anything about one person's care.** On patients it had not seen, it was on the right side of 50% about 72 times in 100. Always guessing "alive" would be right 52 times in 100.

## How to use it

- **One patient:** double-click `patient_page.html`. It opens in your web browser. Fill in the form and press "Work out the chance". It works without internet, and nothing you type is sent or saved.
- **Many patients:** run `python3 predict.py new_patients.csv out.csv`. The new file needs the same columns as your spreadsheet. Both ways give the same answer.

You will need hospital records for some boxes, above all the APACHE III severity score and the coma score. Leave a measurement blank if it was not taken.

## How good it is

I tested it in two ways, each time on patients the tool had not learned from.

| Test | Right side of 50% | Ranking score (AUC) |
|---|---|---|
| 981 patients set aside before I chose the method | 74 in 100 | 0.81 |
| All 4,905 patients, tested in five rotating groups | 72 in 100 | 0.80 |

The ranking score means this: take one patient who lived and one who died, and the tool gives the higher chance to the one who lived about 80 times in 100. A coin flip would score 50. I expect about 72 in 100 and 0.80 on new patients like yours.

The percentages can be read at face value for groups of patients:

| When the tool said | Actually alive at six months | Patients |
|---|---|---|
| 0% to 20% | 10 in 100 | 698 |
| 20% to 40% | 29 in 100 | 925 |
| 40% to 60% | 49 in 100 | 1,162 |
| 60% to 80% | 71 in 100 | 1,328 |
| 80% to 100% | 89 in 100 | 792 |

An answer near 50% means the tool does not know.

## What matters most

In order: the severity score, the type of illness and whether cancer has spread, the coma score, how much help the person needs with daily activities, whether there is a do-not-resuscitate order, and age. Single blood tests add little beyond these. These are patterns, not causes.

## Before you use it

- **It is not a medical device.** Nobody has checked it in a real hospital. A doctor should not rely on it, and neither should a family.
- **The patients are from the early 1990s.** Care has changed, so the chances may be wrong for patients today.
- **It only fits similar patients:** seriously ill adults in hospital with one of the eight illnesses on the form, judged on day 3 of the study.
- **It is weaker for some people.** Ranking is poorest for heart failure and for organ failure with cancer (about 0.71). It is also weaker once the first days have passed: among patients who lived more than a week, it is about 0.77.
- **Blanks cost accuracy.** With an extra 3 in 10 cells emptied at random, the ranking score fell from 0.81 to 0.77.
- **A do-not-resuscitate order can partly cause the outcome,** because it changes the care given. A low percentage must never be used as a reason to give less care.

## Choices I made for you

- Your file has 4,905 patients, not about 6,000. Please check whether some are missing.
- I did not let the tool see the death and follow-up columns when predicting, because they contain the answer.
- When there was no do-not-resuscitate order, I ignored the "day of order" column. There it seems to record when the patient left or died.
- I left out race, income and education. Leaving them out did not make the tool less accurate.
- "Alive after six months" means alive after day 182. Every patient in your file was followed long enough to know this.
- The method averages two models, a formula-based one (logistic regression) and one built from many small decision trees. The average did slightly better than either alone.

The other files are support: `model.json` is needed by `predict.py`, so keep them together. `train.py`, `build_page.py`, `page_template.html` and `cv_predictions.npy` are only for rebuilding the tool.
