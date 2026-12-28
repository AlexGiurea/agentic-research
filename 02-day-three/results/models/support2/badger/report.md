# Six-month survival estimator

## Can you trust it?
As a rough guide for patients like the ones in your file, yes. For deciding anything about a real person's care, no, not on its own. It is right about 73 times in 100, so it is wrong about 1 time in 4.

## What it does
You give it a spreadsheet of new patients laid out like `patients.csv`. It gives back, for each one, the chance (0 to 1) of being alive 182 days later.

    python3 predict.py new_patients.csv out.csv

It learned from your 4,905 patients. About 52 in 100 were alive at six months. It averages four standard prediction methods.

It is meant to be used around **day 3 in hospital**, and uses only what would be known by then: age, sex, type of illness, cancer, other illnesses, day-3 measurements and blood tests, and daily-living scores.

It deliberately ignores some columns, such as days of follow-up, death in hospital, length of stay, bills and the two-month follow-up result. These either give away the answer or are only known later. Using them would make the tool look far better than it really is.

## How good it is
I tested it on 981 patients (1 in 5) that the tested version had never learned from. The final version then learned from all 4,905.

| Measure | Result |
|---|---|
| Right answer, calling 50% or more "alive" | 73% (likely range 70-76%). Always guessing "alive" gets 52% |
| Ranking score (AUC): given one survivor and one non-survivor, how often the survivor gets the higher number | 81% (likely range 78-84%). A coin flip is 50% |

Do the percentages mean what they say? Broadly, yes:

| Tool said | Patients | Average said | Actually alive |
|---|---|---|---|
| 0-20% | 138 | 13% | 8% |
| 20-40% | 214 | 30% | 31% |
| 40-60% | 241 | 51% | 51% |
| 60-80% | 249 | 70% | 76% |
| 80-100% | 139 | 85% | 88% |

It is somewhat weaker for some groups. The ranking score was about 77% for heart, lung and liver disease (COPD/CHF/Cirrhosis) and 76% for coma. The coma group was small (62), so that figure is shaky.

## What it relies on most
1. An overall "how sick are they" score taken from day-3 measurements (`aps`).
2. The type of illness and whether there is cancer.
3. Whether a "do not resuscitate" (DNR) order was in place by day 3.
4. Coma score, then age.

This shows what the tool leans on, not what causes death.

## Before you use it
- **The DNR order.** It reflects decisions by doctors and families, not only the patient's health. A low number for such a patient must never be used to justify doing less for them. In earlier testing, leaving DNR out lowered the ranking score by about 1 point. To get an estimate that does not count an order, clear that patient's `dnr` cell (this is treated the same as no order).
- **Empty cells are allowed, but cost accuracy.** With a random 20% of cells blanked in testing, it was right 71% of the time; with 50% blanked, 68%. Real gaps may not be random, and a nearly empty row gets a number that means very little.
- **The data is old and specific.** It appears to come from a US study of seriously ill hospital patients, with follow-up to the end of 1994. Treatment has changed. Do not use it for healthy people, mildly ill patients, children, or a different kind of hospital without testing it there first.
- **A percentage is not a fate.** "30%" means that of 10 similar patients, about 3 were alive at six months.
- **Privacy.** `patients.csv` is patient data, so share this folder only with people allowed to see it.

## Files
`predict.py` and `features.py` make predictions using `model.joblib`. `train.py` repeats the main test and rebuilds the model.
