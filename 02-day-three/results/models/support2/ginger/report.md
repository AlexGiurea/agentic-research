# Will this patient be alive in six months?

## Can you trust it?
As a rough guide to the odds, yes, for patients like the ones in your file. As the basis for a decision about one person's care, no. It is often unsure and sometimes wrong.

## What I built
A program that reads a spreadsheet of new patients and gives each one a chance, from 0 to 1, of being alive six months (182 days) later. 0.80 means "of 100 patients like this, about 80 were alive". It combines five standard prediction methods and averages their answers.

To use it, put new patients in a file with the same column names as yours, and have someone run:

    python3 predict.py new_patients.csv out.csv

The answers appear in `out.csv`, in the same order as your patients.

## How good it is
I tested it on 4,905 patients, each time scoring patients the program had not learned from.

- **Yes/no calls** (counting 50% or more as "alive"): right for about **72 in 100**. Always guessing "alive" would be right for 52 in 100.
- **Ranking:** given one patient who lived and one who died, it gives the survivor the higher chance about **80 times in 100** (this score is called AUC; 50 is a coin toss).
- **Are the percentages honest?** Mostly:

| When it said | Share actually alive |
|---|---|
| 10-20% | 11% |
| 30-40% | 36% |
| 50-60% | 54% |
| 70-80% | 76% |
| 80-90% | 89% |

- **Clear cases:** about 1 patient in 4 got 80% or higher, or 20% or lower. Those yes/no calls were right about 89 times in 100. The rest are much less certain.

## What matters most to its answers
In order: an overall sickness score taken in hospital (`aps`), whether there is cancer and if it has spread, how well the person managed daily activities, the coma score, the type of illness, and age. These are patterns the program found, not proof of what causes death.

## Before you use it
- **It is meant for the third day of the study stay.** I left out things only known later or that depend on how things went: length of stay, costs, treatment intensity over days 3-25, death in hospital, the two-month follow-up column and "do not resuscitate" orders. Some of these would make test scores look far better and be useless for a new patient.
- **Old data.** Follow-up ended in 1994. Treatment has changed since, so today's patients may do better than it says.
- **Only very sick hospital patients.** Do not use it on healthy people or ordinary clinic visits. I have not tested it on any other hospital's records.
- **Weaker for some illnesses.** Ranking is poorer for heart failure (71), lung cancer (73), colon cancer (72) and organ failure with cancer (69).
- **Blanks cost accuracy.** It still answers when cells are empty. With only age, sex, illness type, cancer and number of other illnesses, ranking falls from 80 to 66 and yes/no calls to 63 in 100. A completely empty row still gets an answer of about 53%, which tells you nothing.
- **Small groups** (for example, 36 Asian patients) are too few to say how well it works for them.

On new patients of the same kind I expect about 72 in 100 correct yes/no calls and a ranking score of about 79.
