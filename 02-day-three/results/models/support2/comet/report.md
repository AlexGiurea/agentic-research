# Chance of being alive after six months

## The short answer: can you trust it?
**As a rough guide, yes. As a verdict on one person, no.**
It gets the yes/no answer right for about **72 or 73 patients out of 100**. Always guessing "alive" would be right for 52 out of 100.

## What I built
A program that reads a list of patients and gives each one a number from 0 to 1. A 0.80 means: of 100 patients who look like this, about 80 were alive six months later.
It combines five different prediction methods and averages their answers. It learned from the 4,905 patients in your file.

To use it (someone comfortable with a computer's command line can do this):

    python3 predict.py new_patients.csv out.csv

The new file needs the same column names as `patients.csv`. Empty cells are allowed. The outcome columns (`death`, `d.time`) can be left out and are never read.

## How good it is
I tested it on patients it had not seen while learning.

- **Accuracy: 72.7%** (counting 50% or more as "will be alive").
- **Ranking: 0.81 out of 1.** Pick one patient who survived and one who did not: it gives the survivor the higher number about 81 times in 100. A coin toss scores 0.50.

The percentages match what happened reasonably well:

| When it said about | This share were actually alive |
|---|---|
| 8% | 3% |
| 15% | 11% |
| 25% | 23% |
| 35% | 37% |
| 45% | 44% |
| 55% | 53% |
| 65% | 68% |
| 75% | 74% |
| 85% | 89% |
| 92% | 94% |

- When it says **below 20% or above 80%** (about 3 patients in 10), it is right about 90 times in 100.
- When it says **35% to 65%** (about 35 patients in 100), it is right only about 57 times in 100, not much better than a coin toss. Read these as "we don't know".

For new patients I expect slightly lower figures than my test: about 72.5% accuracy and 0.80 ranking.

## What it relies on most
The type of illness (including cancer) and an overall score of how sick the patient is (`aps`). Then, much less: whether there is a do-not-resuscitate order, daily-activity ability, coma score and age. This shows what the program uses, not what causes death.

## Before you use it
- **Do not use it to decide anyone's care.** It is not a medical tool and no doctor has checked it.
- **It only knows this kind of patient:** very ill adults in hospital with the illnesses listed below. It means nothing for healthy people or other illnesses.
- **The data is old.** The column notes show follow-up ending in December 1994. Treatment has changed, so today's chances may well be different.
- **It needs information from around day 3 of the study** (blood tests, vital signs and so on). The more you leave empty, the less reliable it is. I did not measure how much.
- **The do-not-resuscitate order reflects a choice made by patients, families and doctors.** The program may partly be repeating their judgement, and a low number should never be a reason to do less for someone.
- **It works better for some illnesses than others:**

| Illness group (as named in the file) | Patients | Right answers out of 100 |
|---|---|---|
| Coma | 314 | 77 |
| CHF (heart failure) | 727 | 75 |
| Organ failure with cancer (MOSF w/Malig) | 397 | 74 |
| Organ failure or sepsis (ARF/MOSF w/Sepsis) | 1,920 | 73 |
| Cirrhosis (liver) | 281 | 73 |
| COPD (lung disease) | 513 | 72 |
| Colon cancer | 259 | 69 |
| Lung cancer | 494 | 68 |

Some of these look good partly because one outcome is much more common in that group. For example, 73 in 100 heart failure patients were alive.

## Files
`predict.py` and `features.py` run the model, `model.joblib` is the saved model, `train.py` repeats the test and rebuilds the model, and `claim.json` holds my expected scores.
