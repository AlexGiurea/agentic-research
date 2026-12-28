# Chance of being alive six months after arrival

## What I built
A program that reads a list of new patients and gives each one a chance, from 0 to 1, of being alive 182 days after arrival (0.70 means 70%). It learned from your 6,000 past patients and uses only what is known by day 3.

To use it, put the new patients in a file with the same columns as `patients.csv` and run:

    python3 predict.py new_patients.csv out.csv

The answers are in `out.csv`, in the same order as your patients.

## How good it is
These figures come from testing on past patients the program had not learned from.

- **Ranking:** take one patient who survived and one who did not. The program gives the survivor the higher chance about 82 to 83 times in 100. A coin toss would manage 50. (This score is called AUC.)
- **Yes or no:** if "50% or more" means "will be alive", it is right for about 74 patients in 100. It is wrong for about 1 in 4.
- **Are the percentages honest?** In testing, yes:

| The program said | Patients actually alive |
|---|---|
| under 20% | 9 in 100 |
| 20 to 40% | 32 in 100 |
| 40 to 60% | 50 in 100 |
| 60 to 80% | 70 in 100 |
| over 80% | 89 in 100 |

On new patients I expect about 82 (ranking) and 74 in 100 (yes or no). When it learned from earlier patients and was tested on later ones (April 2023 onwards), the ranking score was 82.

## What matters most
In order of how much the program relies on them. In your records, about 50 in 100 patients were alive after six months.

1. **Blood tests, above all the kidneys.** With the weakest kidney results (the lowest quarter), 20 in 100 were alive. With the strongest quarter, 80 in 100. Low albumin (a protein in the blood) and high lactate (a sign the body is under strain) are also bad signs.
2. **Age.** Aged 61 or under: 71 in 100 alive. Aged 80 or over: 29 in 100.
3. **Breathing, pulse and similar signs.** For example, fast breathing on day 3: 32 in 100 alive. Slow, calm breathing: 65 in 100.
4. **The main illness.** Advanced cancer (32 in 100) and liver failure (43 in 100) did worst. The other illnesses were between about 52 and 59.
5. **Palliative care team or feeding tube by day 3.** About 24 in 100 of these patients were alive.

Being able to walk without help, not being confused, and not coming from a care home also go with better survival, but add less once the items above are known.

These are links, not causes. For example, the palliative care team is called *because* someone is very ill. It does not mean the team, or a feeding tube, shortens life.

## What I left out on purpose
Some columns are only known after day 3, or may be: where the patient went, the bill, length of stay, days on antibiotics, nursing hours, highest lactate, the last physiotherapy score, ward changes and dates of death. Using them would make the test scores look far better than the program could really do on day 3.

I also left out the dietitian score. The spreadsheet does not say when it was taken, and it made almost no difference.

## Before you use it
- **It is a guide, not a verdict.** A patient shown as 20% may well live, and one shown as 80% may die. Do not use the number on its own to decide about anyone's treatment. A doctor should look at the patient.
- **Fill in the dates.** The palliative care team and feeding tube only count if their date column shows day 1, 2 or 3 (day 1 is the arrival day). A "yes" with no date is ignored.
- **Empty cells are allowed**, but the more that is empty, the less the number means. Even a completely empty row gets a number, so check for those. Spell words and column names as they are in `patients.csv`, otherwise they are treated as empty.
- **It has only seen patients like yours** (very ill, arriving 2021 to early 2024). It has not been tested at another hospital. If care or patients change, it should be checked again against what actually happened.
- **It is for day 3.** It is not meant for patients who have died before then, or for use on day 1.
- **Do not judge it by running it on `patients.csv`.** It learned from those patients, so it will look better than it is.
- **Keep the files private and together.** `predict.py` needs `features.py`, `train.py` and `model.joblib` beside it.
