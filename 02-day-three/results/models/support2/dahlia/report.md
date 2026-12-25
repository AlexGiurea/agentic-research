# Chance of being alive six months later

## What I built

A tool that reads a list of new patients and gives each one a percentage: the chance of being alive six months (182 days) later. It learned from your 4,905 patients, of whom 52 out of 100 were alive at six months. It uses only what is known by day 3 in the study.

It is the average of three different methods, which did a little better together than any one alone.

To use it, put the new patients in a file laid out like `patients.csv` and ask whoever helps you with the computer to run:

    python3 predict.py new_patients.csv out.csv

`out.csv` lists one number per patient, in the same order. 0.70 means a 70% chance of being alive.

## How good is it?

I tested it by hiding one fifth of the patients, letting it learn from the rest, and checking its answers on the hidden ones. This was repeated until every patient had been hidden once.

- **Right about 73 times out of 100** when "50% or more" is read as "will be alive". Always guessing "alive" would be right 52 times.
- **Ranking score (AUC) about 0.81.** Take one patient who survived and one who did not: the tool gives the survivor the higher number about 81 times in 100. 0.50 is a coin toss, 1.00 is perfect.
- **The percentages are close to what happened:**

| Tool said | Patients | Actually alive |
|---|---|---|
| 0 to 20% | 677 | 9 in 100 |
| 20 to 40% | 928 | 29 in 100 |
| 40 to 60% | 1,228 | 49 in 100 |
| 60 to 80% | 1,321 | 72 in 100 |
| 80 to 100% | 751 | 89 in 100 |

When the tool is very sure (80% or more, or 20% or less) it is right about 90 times in 100. That is only about 3 patients in 10. For many others it is close to a toss-up.

It is less good at telling apart patients who have the same illness. This is most true for heart failure and for multiple organ failure with cancer (ranking score about 0.71).

## What matters most

In order of how much the tool relies on it:

1. **How sick the person is on day 3.** This is an overall sickness score (`aps`) and a coma score (`scoma`). Of patients with the lowest sickness scores (25 or less), 65 in 100 were alive. With the highest (over 75), only 14 in 100. With a deep coma score (over 40), 24 in 100.
2. **Which illness, and cancer.** Alive at six months: heart failure 73 in 100, lung disease (COPD) 66, organ failure with infection 54, liver cirrhosis 53, colon cancer 52, lung cancer 36, organ failure with cancer 26, coma 24. Cancer that had spread: 37 in 100. No cancer: 59.
3. **A "do not resuscitate" order by day 3.** 22 in 100 alive with one, 58 without. The order does not by itself cause this. It is mostly a sign that doctors and family already saw the person as very ill.
4. **Needing help with daily activities** such as dressing or bathing. No help needed: 60 in 100 alive. Help with nearly everything: 35.
5. **Age.** Up to 50: 59 in 100. Over 80: 45. It matters less than you might expect in this group of very ill people.

Single blood tests, heart rate, blood pressure and so on add only a little once the items above are known. This may be partly because the sickness score already sums up much of them.

These are patterns in your list. They do not show that changing one of these things would change what happens.

## Before you use it

- **Do not use it on its own to decide anyone's care.** It is a rough guide. A doctor knows things that are not in the spreadsheet.
- **Fill in as much as you can, above all the sickness score, coma score and illness.** Blank cells are allowed, but the number gets less reliable. In a test with one cell in five blanked at random, it was right about 70 times in 100 instead of 73. Without the two scores, about 65. With only age, sex and illness it was right only about 52 times and gave numbers that were much too hopeful, so do not trust those.
- **The data is old.** The source notes say deaths were tracked up to the end of 1994. Treatment has changed since, so today's chances may well be different.
- **It is only for patients like these:** very ill adults in hospital with one of the eight illness groups listed above. It has not been tested on patients from anywhere else.
- **Some columns are left out on purpose** because they are only known after day 3 or reveal the answer: length of stay, death in hospital, days of follow-up, costs and charges, the average treatment score for days 3 to 25, and the two-month condition (`sfdm2`). I also left out `adlsc`, a partly filled-in version of the daily activity score, because I could not tell how its gaps were filled.
- **Race, income and years of schooling are not used.** Adding them did not make an earlier version of the tool any better.

## Files

- `predict.py` makes the predictions. It needs `common.py`, `model.py` and `model.joblib` beside it.
- `train.py` rebuilds the model from `patients.csv` and prints the test results.
- `claim.json` holds my expected scores on new patients: AUC 0.805, accuracy 0.727.
