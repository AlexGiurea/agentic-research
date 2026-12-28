# Chance of being alive six months after arrival

## What you have
A small program that reads a list of patients and gives each one a percentage: the chance of being alive 182 days after they came in. It is meant to be used **on day 3**. It learned from your 6,000 past patients, of whom 50% were alive at six months.

To run it, someone puts the new list (same layout as yours) in this folder and types:

`python3 predict.py new_patients.csv out.csv`

The answers are in `out.csv`, one per patient, in the same order. 0.70 means 70%. Empty cells are allowed.

## How good is it?
I tested it on patients it had not seen while learning.

- **Alive or not:** if you call 50% or more "alive", it is right for about **74 in 100** patients, and wrong for about 26. Guessing would be right for about 50.
- **Ranking:** given one patient who lived and one who died, it gives the higher chance to the one who lived about **83 times in 100**.
- **The percentages can be taken at face value for groups.** They matched what really happened:

| The program said | Patients | Really alive at six months |
|---|---|---|
| under 10% | 622 | 4% |
| 20-30% | 577 | 28% |
| 40-50% | 526 | 44% |
| 60-70% | 596 | 65% |
| 80-90% | 738 | 85% |
| over 90% | 461 | 94% |

When I taught it on 2021-2022 only and tested it on later patients, it did slightly worse (73 in 100 right, ranking 82 in 100).

## What matters most
Strongest first:

1. **Age.** Alive at six months: 74% of those under 60, 29% of those aged 80 or over.
2. **Kidney function on day 3 (eGFR).** Alive: 80% with a value of 90 or more, 10% with a value under 30.
3. **Main illness.** Advanced cancer (32% alive) and liver failure (43%) did worst. Major bleeding (59%) and pneumonia (55%) did best.
4. **A feeding tube, or a visit from the palliative care team, by day 3.** About 24% alive in each group, against 53% of the others.
5. **Signs on day 3.** Fast breathing, fast pulse, low albumin, confusion and high lactate all lower the chance.

Smaller effects: walking without help before the stay raises the chance. Fever, high CRP, low blood pressure, high troponin and falls lower it. Sex, weight and how the patient arrived hardly matter once the rest is known.

These are links, **not causes**. A feeding tube goes to patients who are already very ill. The numbers do not show that the tube, or palliative care, does harm.

## Please know before using it
- **It is not a decision-maker.** Do not use it alone to start, stop or limit care. If care was limited for some past patients because they were expected to die, the program has learned that too. A 10% chance still means about 1 in 10 lives.
- **I left out everything not known on day 3:** where the patient went, cost, ward moves, total antibiotic days, average nursing hours, highest lactate, last physiotherapy score, and all leaving and death dates. Some would make the program look better, but you would not have them on day 3.
- **The dietitian score is also left out,** because your notes do not say on which day it was given. Adding it made almost no difference.
- **Palliative care and feeding tube count only if their date is day 1, 2 or 3.** Fill in the date (and the arrival date). A "yes" without a date is ignored.
- **Please have someone check the kidney values.** Patients with "kidney failure" have the same kidney values as everyone else in your list, which is odd. Kidney function is one of the strongest clues. Without it, the program is still right for about 74 in 100, with slightly weaker ranking (82 instead of 83).
- **It only fits patients like yours.** Everyone in your list was still in hospital on day 3. It has not been tested in another hospital, or on patients who left or died earlier.
- **Many empty cells make it less sure.** With nothing filled in, it says about 49%, which means "I don't know".
- **Check it again** on your newest patients, about once a year.

## Files
`predict.py` is the program. It needs `features.py` and `model.joblib` beside it. `train.py` rebuilds the model from `patients.csv`. `claim.json` holds the results I expect on new patients.
