# Chance of being alive six months after arrival

## What I built
A small calculator. On day 3 of a hospital stay it gives each patient a chance, from 0 to 1, of being alive six months (182 days) after arrival. Multiply by 100 for a percentage: 0.72 means 72%.

It learned from your 6,000 earlier patients. About half of them (50%) were alive at six months.

To use it, someone runs this in this folder:

    python3 predict.py new_patients.csv out.csv

`new_patients.csv` is laid out like `patients.csv`. The answers are written to `out.csv`, in the same order.

## How good it is
I tested it on patients it had not learned from, including the most recent ones (2023 onwards).

- **Right or wrong at the 50% line:** right for about **74 out of 100** patients. Guessing would get about 50. So about 1 in 4 is wrong.
- **Ranking:** take one patient who survived and one who did not. It gives the survivor the higher chance about **82 times out of 100**. (This score is called AUC.)
- **Percentages:** they match what happened well. In the test, of the patients given about 75%, roughly 75 in 100 were alive.
- **Clear cases:** of patients given under 20%, about 10 in 100 were alive. Of those given over 80%, about 89 in 100 were alive. About 6 in 10 patients fall in between, where the answer is really uncertain.

## What matters most
The first three are far more important than the rest.

| Order | What | In easy words | Alive at six months in your data |
|---|---|---|---|
| 1 | Age | Older patients survive less often. | under 60: 74%; 70 to 79: 45%; 90 and over: 20% |
| 1 (about equal) | Kidney function on day 3 (eGFR) | Weaker kidneys, lower chance. | weakest quarter: 20%; strongest quarter: 80% |
| 1 (about equal) | Main illness | Advanced cancer is worst, then liver failure. | advanced cancer 32%; liver failure 43%; most others 52% to 59% |
| 4 | Feeding tube by day 3 | A sign of being very unwell. | with: 24%; without: 53% |
| 5 | Palliative (comfort) care team by day 3 | Doctors already had serious concerns. | with: 24%; without: 53% |

Smaller signs: fast breathing, fast pulse, confusion, low albumin (a blood protein), poor nutrition, fever, and needing help to walk. Some of these look large on their own (care home residents: 25% alive; confused: 30%), but they add less once the things above are known.

Being male or female, and how the patient came in, made almost no difference.

These are **links, not causes**. A feeding tube or a comfort care visit does not by itself mean that it shortens life. Do not use these numbers to decide whether someone should get either.

## Things to know before using it
1. **It is a guide, not a verdict.** A 20% patient can live and an 80% patient can die. It should never decide on its own what care someone gets.
2. **Only for patients still in hospital on day 3.** Everyone in your list stayed at least that long.
3. **I left out information that is only known later**, such as the total bill, length of stay, where the patient went, the highest lactate of the whole stay, total antibiotic days, nursing hours, ward moves and the last physiotherapy score. Some of these would make the test scores look better, but you would not have them on day 3.
4. **Feeding tube and comfort care need a date.** They count only if the date is day 1, 2 or 3 (day 1 is the arrival day). Fill in the arrival date and, if it happened, the tube or team date. A "yes" with no date is ignored.
5. **One assumption to check:** I used the dietitian's first score. Your file does not say when it was taken. It looks like it is taken early. If it is often taken after day 3, please tell whoever maintains this.
6. **Empty boxes are allowed**, but the more that is empty, the less the number can be trusted. A nearly empty row still gets a number, and that number means very little.
7. **Your hospital only, and that period.** It was learned and tested on your own list. Before using it elsewhere, or after big changes in treatment, check it again against what really happened.
8. **Talking to families:** a percentage describes a group of similar patients, not one person's future.

## For a technical helper
The model is a regularised logistic regression (`features.py`, `train.py`, `model.joblib`). It did slightly better than LightGBM, XGBoost and a random forest. Five-fold cross-validation: AUC 0.829, accuracy 0.745. Trained before 2023 and tested on later arrivals: AUC 0.822, accuracy 0.737. The order of importance comes from shuffling each item in the later patients and measuring the drop in AUC.
