# Six-month survival tool

## What you have
- **page.html**: double-click it to open in a web browser, type in a patient, and read the chance of being alive after six months. It works offline.
- **predict.py**: scores a whole spreadsheet at once: `python3 predict.py new_patients.csv out.csv`
- **train.py** rebuilds the model from patients.csv and re-runs the tests. **build_page.py** then rebuilds the page. (features.py, score.py and model.json are parts the tool needs.)

## How accurate it is
I tested it on patients it had not learned from: the 4,905 rows in your file were split into ten parts, and each part was predicted by a model built from the other nine. (Your file has 4,905 patients, not about 6,000.)

| Measure | Result |
|---|---|
| Right call, using 50% as the dividing line | **73 out of 100** (always guessing "alive" would get 52) |
| Ranking score (AUC): given one survivor and one non-survivor, how often the survivor gets the higher chance | **80 out of 100** |

The percentages can be taken roughly at face value:

| Tool said | Patients | Average it said | Actually alive |
|---|---|---|---|
| 0-20% | 792 | 11% | 11% |
| 20-40% | 855 | 30% | 31% |
| 40-60% | 1,093 | 50% | 49% |
| 60-80% | 1,285 | 70% | 70% |
| 80-100% | 880 | 86% | 88% |

About one patient in three gets a clear answer (below 20% or above 80%), and there the call was right 88 times in 100. For many others it is close to a coin toss.

It is weaker within some illness groups: the ranking score is about 0.70 for heart failure (CHF) and for multiple organ failure with cancer, against 0.80 for the sepsis group.

## What matters most to the estimate
In order: the day-3 severity score (APS), whether there is cancer and whether it has spread, the main illness group, a "do not resuscitate" order, age, and the coma score. These are patterns in the data, not proof of cause.

## Before you use it
1. **Do not use it on its own to decide anyone's care.** It is wrong about one time in four.
2. **It is meant for day 3 of a hospital stay**, for very ill adults with the eight illness types in your file.
3. **The data are old.** The column notes show deaths were tracked to the end of 1994. Treatment has changed, and it has not been tested at any other hospital or time. Check it on recent patients before relying on it.
4. **Fill in as much as you can.** With only age, sex, illness group, cancer and number of other illnesses, it was right only 63 times in 100 (ranking score 0.66). Without the APS score the ranking score drops from 0.80 to 0.77.
5. **I deliberately ignored some columns** because they are only known later, and using them would make the test look far better than real life: death in hospital, length of stay, days of follow-up, bills and costs, the average treatment intensity over days 3-25, the later follow-up status (sfdm2), and "do not resuscitate" orders made after day 3.
6. **A "do not resuscitate" order lowers the estimate** partly because it reflects doctors' own judgement and choices about treatment. It must not be read as a reason to make or avoid such an order.
7. Sex, race and income are among the inputs. They have not been checked for fairness between groups.

## Method, briefly
An average of two standard methods (logistic regression and boosted decision trees, using LightGBM). I compared these with random forests and XGBoost; the differences were very small. Because the method was chosen using this same file, real results may be slightly lower than those above.
