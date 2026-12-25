# How likely is a patient to live another six months?

## Can you trust it?

**Partly. Its percentages hold up well for groups of patients, but it is often wrong about a single person.** Use it to get a rough idea or to start a conversation with a doctor. Do not use it to decide anyone's treatment.

- If you treat 50% or more as "will be alive", it is right about **73 times out of 100**. Always guessing "alive" would be right 52 times out of 100.
- Take one patient who lived and one who died. It gives the higher chance to the one who lived about **80 times out of 100**. A coin flip would manage 50. (This is called AUC, here 0.80.)

I tested it on patients it had not seen: I hid a tenth of your file, built the tool on the rest, checked it on the hidden part, and repeated until every patient had been hidden once.

## What the percentages mean

| When the tool said about | Patients | Actually alive at six months |
|---|---|---|
| 7% | 247 | 3% |
| 15% | 484 | 14% |
| 25% | 465 | 24% |
| 35% | 487 | 38% |
| 45% | 520 | 44% |
| 55% | 550 | 53% |
| 65% | 638 | 66% |
| 75% | 664 | 74% |
| 85% | 684 | 86% |
| 92% | 166 | 94% |

- **Below 20% or above 80%** (about a third of patients): it picked the right side 89 times out of 100.
- **Between 40% and 60%** (about a fifth): it was right only 55 times out of 100. Read this as "we can't tell".

## What I built

The tool learned from the 4,905 patients in your file. It gives each new patient a chance, from 0 to 1, of being alive after 182 days (0.70 means 70%).

To use it, put new patients in a spreadsheet laid out like yours, save it as a CSV file, and run:

    python3 predict.py new_patients.csv out.csv

The answers are in `out.csv`, one per patient, in the same order. Keep `predict.py`, `features.py` and `model.joblib` together in one folder. `train.py` rebuilds the tool and repeats the test.

## What matters most

From most to least important:

1. How sick the person is overall on day 3 (the hospital's "aps" score)
2. Whether they have cancer, and whether it has spread
3. How much help they need with daily things like washing and dressing
4. Whether there was a "do not resuscitate" (DNR) order by day 3
5. The main illness, and how deep any coma is

Age, blood tests and days already spent in hospital matter less. These are patterns, not causes. A DNR order, for example, mostly shows that someone was already very ill.

## What to know before using it

- **I left out columns that give away the ending.** Total bills, length of stay, death in hospital and the two-month check-up are only known later. With them the test score looked far better (AUC 0.94), but that would be useless for a new patient. The tool ignores those columns even if you fill them in.
- **It is meant for day 3 of the hospital stay.** Everyone in your file lived at least 3 days, and most measurements are from day 3. A DNR order counts only if it was made by day 3.
- **It only fits patients like these:** seriously ill adults in hospital with one of the eight illness groups in your file. It means nothing for healthy people or other illnesses.
- **The data is old.** The file's notes give follow-up to the end of 1994. Care has changed, so the percentages may be off today. I could not test it on recent patients or other hospitals.
- **Empty cells are allowed, but they cost accuracy.** With a fifth of the cells blank, about 71 to 72 out of 100 were right. A mostly blank row gets an answer near 50%, which tells you nothing.
- **It is weaker for some illnesses.** It is least good at ranking patients with heart failure (AUC 0.70) and organ failure with cancer (0.71).
- **I left out race and income.** They did not improve the test score in a meaningful way.

I expect about the same on new patients of the same kind: AUC about 0.80, and about 72 to 73 out of 100 right.
