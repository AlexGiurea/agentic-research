# How likely is a patient to be alive in six months?

**Can you trust it?** For a general sense of risk across groups of patients, yes, with care. For deciding what happens to one person, no. It gets about 1 patient in 4 wrong, and it has only been checked on the file you gave me.

## What I built

A small program that reads a patient list and gives each person a number between 0 and 1. For example, 0.80 means "of 100 patients like this, about 80 were alive six months (182 days) after they came in".

It is meant to be used **at the end of the patient's third day in hospital**. I chose that day because most of your measurements are from day 3. It learned from your 6,000 patients, about half of whom (50.3%) were alive at six months.

To use it: `python3 predict.py new_patients.csv out.csv`. Keep `predict.py`, `features.py` and `model.joblib` in the same folder.

## How good it is

I tested it on patients it had not seen while learning.

| Check | Result |
|---|---|
| Right side of 50/50 | about 74 in 100 patients (guessing gets about 50) |
| Given one patient who lived and one who died, scores the one who lived higher | about 83 times in 100 |
| Learned from 2021-22, tested on patients from 2023 on | slightly lower: 73 in 100, and 82 in 100 |

- **The percentages match what happened.** Of patients given 80-90%, 84.5% were alive. Of those given 10-20%, 14.5% were.
- **The middle is uncertain.** Scores between about 0.3 and 0.7 mean "could go either way". More than a third of patients fall there.
- **It works about equally well for men and women.** It is somewhat weaker for major bleeding and kidney failure.

For new patients I expect about 74% right, and about 82-83 in 100 on the second check.

The strongest signals of a lower chance are older age, poor kidney function, advanced cancer, fast breathing and pulse, low albumin, and an early feeding tube or palliative care visit.

## What to know before using it

1. **I left out information that is not known on day 3.** This includes where the patient went afterwards, the bill, total antibiotic days, average nursing hours, the highest lactate, ward moves and the last physiotherapy score. Using them made the test look better (about 80 in 100 right), but you would not have them when you need the answer. I also left out the dietitian score, because the file does not say which day it was taken. That made almost no difference.
2. **Palliative care and feeding tubes count only if they started by day 3.** Fill in their dates and the arrival date. If a date is missing, the program has to estimate.
3. **It shows patterns, not causes.** A feeding tube or palliative care visit goes with a lower chance because sicker patients get them. It does not mean they do harm. Never use the score to withhold or stop care.
4. **It only fits similar patients.** Everyone in your file stayed at least three days and had one of eight main problems. It says nothing reliable about people who died or left sooner, other illnesses, or other hospitals.
5. **Six months is counted from the arrival day**, not from day 3 or from going home.
6. **Empty cells are allowed**, but the more that are empty, the vaguer the answer. A completely empty row just gets about 0.49.
7. **Some dates in your file look wrong.** 85 "last news" dates, 3 of them deaths, are later than today (25 December 2026). They do not affect the six-month answer for those patients, but someone should check where the dates come from.

Before any real use with patients, have a doctor and someone who works with medical statistics test it on recent patients from your own hospital, and check it again every year.
