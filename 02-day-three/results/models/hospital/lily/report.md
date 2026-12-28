# How likely is a patient to live another six months?

**Can you trust it?** For groups of patients, yes, within limits. For one person, treat it as a rough guide. It gives the wrong yes/no answer for about 1 patient in 4. It should not decide anyone's care on its own.

## What I built
A small program reads a patient list and gives each person a chance, from 0 to 1, of being alive six months (182 days) after the day they came in. For example, 0.80 means "of 100 patients like this, about 80 are expected to be alive".

It learned from your 6,000 patients, who came in between January 2021 and January 2024. About half (50%) were alive after six months.

**It is meant to be used at the end of day 3 in hospital.** It uses only what is known by then: age, main problem, living situation, earlier illnesses, and the pulse, breathing, blood tests, oxygen and confusion readings. It also uses whether palliative care or a feeding tube had started by day 3.

## What I left out on purpose
Your file also holds things only known later: where the patient went, total cost, number of ward moves, days on antibiotics, highest lactate, average nursing hours, last physiotherapy score, and the leaving and death dates. "Went to: died" gives the answer away. With most of these included, the program looks much better (about 81% right instead of 74%), but that is hindsight. You would not have those facts when you need the prediction.

I also left out the dietitian score, because the file doesn't say which day it was taken. It made almost no difference.

## How good it is
I tested it on patients it had not learned from.

| Test | Right yes/no answers | Ranking score (AUC)* |
|---|---|---|
| Patients held back at random | 75% | 0.83 |
| Learned from 2021-2022, tested on patients from 2023 on | 73% | 0.82 |
| Same as the row above, with all later-stay columns empty, including palliative care and feeding tube | 73% | 0.81 |
| **What I expect on new patients** | **about 74%** | **about 0.825** |

*Take one patient who lived and one who died: this is how often the program gives the one who lived the higher chance. 0.5 is a coin toss, 1.0 is perfect. Always guessing the same answer would be right about 50% of the time.

The chances matched what happened:

| The program said | Patients | Actually alive after six months |
|---|---|---|
| under 10% | 634 | 4% |
| 20-30% | 574 | 28% |
| 40-50% | 522 | 45% |
| 70-80% | 699 | 75% |
| over 90% | 480 | 94% |

- When it is fairly sure (under 20% or over 80%, about 4 in 10 patients), it is right about 9 times in 10.
- Between 40% and 60% it is close to saying "I don't know".
- It worked about equally well for men and women and for each main problem. It was a little weaker for major bleeding and kidney failure.

## Before you use it
1. **Not on the day of arrival.** Everyone in your file stayed until at least day 3. The program knows nothing about people who died or went home sooner.
2. **It has only been tested on this one file.** At another hospital, or years from now, it could be less accurate. Check it on recent patients first, and have a doctor involved.
3. **It shows patterns, not causes.** Patients with an early feeding tube or palliative care died more often because they were sicker. That does not mean the care harmed them, so never use the score as a reason to give or withhold care. Past treatment decisions are also part of what it learned.
4. **Please have someone check the kidney function column (eGFR).** Patients whose main problem was kidney failure have the same normal-looking values as everyone else (about 70 on average), which is odd. The program does rely on this column. Without it, results were only slightly worse (ranking score down by about 0.01), so a mistake there would not explain the results. But if the column is recorded differently in future, the predictions would be off.
5. **Empty cells are fine**, but the more that are missing, the rougher the answer. With 1 in 5 cells emptied at random, it was right 74% of the time instead of 75%. An entirely empty row just gets a middling answer.
6. **Palliative care and feeding tube:** write "no" if it has not started. If it has, write "yes" and fill in the date, as the program needs the date to know it was by day 3.

## How to run it
Keep `predict.py` and `model.json` in the same folder, then:

`python3 predict.py new_patients.csv out.csv`

The new file needs the same columns as yours. The answers come out in the same order as the patients. `train.py` is only needed to rebuild the program from `patients.csv`.
