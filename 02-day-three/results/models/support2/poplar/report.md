# Chance of being alive in six months

## Can you trust it?
**As a rough guide, yes. For decisions about one person's care, no.** It is much better than guessing, but it is wrong about 1 time in 4.

## What I built
A program that reads a patient's details and gives a number from 0 to 1. 0.80 means "about 80 out of 100 patients like this were alive six months later". It combines four standard methods and averages their answers.

    python3 predict.py new_patients.csv out.csv

`new_patients.csv` has the same columns as `patients.csv`. Cells you don't know can be left empty. The `death` and `d.time` columns are ignored, because they are the answer.

## How good it is
I tested it on patients it had not learned from (hiding one tenth at a time, until all 4,905 had been tested).

| Test | Result |
|---|---|
| Right answer (alive or not), calling 50% or more "alive" | about **72 in 100** |
| For comparison: always saying "alive" | 52 in 100 |
| Picking which of two patients survived, when one did and one didn't | about **80 in 100** (this is the "AUC", 0.80) |

The percentages mostly match what really happened:

| The tool said | Patients | Average it said | Really alive |
|---|---|---|---|
| 0 to 20% | 688 | 12% | 9% |
| 20 to 40% | 911 | 30% | 29% |
| 40 to 60% | 1,215 | 50% | 50% |
| 60 to 80% | 1,314 | 70% | 71% |
| 80 to 100% | 777 | 86% | 89% |

- When it says below 20% or above 80%, its yes/no call was right about 9 times in 10.
- When it says 40 to 60%, it is close to a coin toss (54 in 100). Read that as "can't tell".

**Missing information makes it worse.** If 1 cell in 10 is left empty at random, it gets about 72 in 100 right. With 3 in 10 empty, about 70.

**It is not equally good for every illness.** It separates survivors less well for heart failure (CHF) and for multiple organ failure with cancer (0.71, against 0.80 overall).

## What matters most to the tool
Roughly in order:
1. How sick the body is overall in the first days (the `aps` score).
2. Whether there is a "do not resuscitate" order.
3. Whether there is cancer, and whether it has spread.
4. How much help the person needs with daily tasks.
5. The type of illness.
6. The coma score.

Age and single blood tests add less once the items above are known. This shows what the tool relies on, not what causes death.

## Before you use it
- **Old data.** Follow-up in this file ended in 1994. Treatments have changed, so today's chances may well be different.
- **Only very sick hospital patients,** with details taken around day 3 of the study. Do not use it for healthy people or other settings. I have not tested it on any other hospital or file.
- **The "do not resuscitate" order is a choice made by people,** often because they already expect death. The tool partly repeats that judgement. A number from it should never be the reason for such an order or for giving less treatment.
- A low number does not mean a person will die. Of those given under 20%, about 1 in 11 were still alive.
- The file holds patient details, so keep it private.

## Files
`predict.py` (run this), `model.joblib` (the saved tool), `features.py` and `models.py` (used by it), `train.py` (repeats the test and rebuilds the tool), `compare.py` and `blend.py` (how I chose the methods).
