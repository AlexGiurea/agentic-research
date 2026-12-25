# Will this patient be alive in six months?

## Can you trust it?
**As a rough guide, yes. As the basis for a decision about one person's care, no.** It is right about three times in four, so about one time in four it is wrong.

## What I built
`predict.py` takes a file of patients (same columns as yours) and gives each one a chance, from 0 to 1, of being alive after six months (182 days). You run it like this:

    python3 predict.py new_patients.csv out.csv

It combines three standard prediction methods and averages their answers. It uses only what is known by day 3 in the study.

## How good it is
I tested it on patients it had not learned from (by repeatedly hiding a tenth of your file from it).

| Measure | Result |
|---|---|
| Correct yes/no answer (alive if the chance is over 50%) | about 73 in 100 |
| Always guessing "alive", for comparison | 52 in 100 |
| Given one patient who lived and one who died, gives the survivor the higher chance | about 81 in 100 (AUC 0.81) |

On new patients I expect about 72 in 100 correct and an AUC of about 0.80.

**The percentages mean roughly what they say**, though at the extremes reality was a bit more extreme than the tool:

| Tool said | Actually alive |
|---|---|
| under 10% | 3% |
| 20 to 30% | 20% |
| 40 to 50% | 46% |
| 60 to 70% | 68% |
| 80 to 90% | 90% |

- When it is confident (under 20% or over 80%; a bit over a quarter of patients), it was right about 91 times in 100.
- When it says 35% to 65% (over a third of patients), it was right only about 57 times in 100, not much better than a coin toss. Read those as "don't know".

## What matters most
In order, for this tool:
1. **How sick the patient is on day 3** (the illness severity and coma scores), by far the most.
2. **Whether they have cancer**, and whether it has spread.
3. **Whether there is a "do not resuscitate" order** by day 3.
4. **The type of illness**, and **whether they could manage daily tasks** such as washing and dressing.
5. Blood tests, age and days already in hospital add a little.

The severity score is partly worked out from blood tests and vital signs, so those matter more than their low place suggests. These are patterns, not proof of cause.

## Before you use it
- **Some columns would have been cheating, so I left them out.** Length of stay, costs, death in hospital and the two-month follow-up are only known after day 3. A tool using them would look better in testing and fail in real use. The "do not resuscitate" date needed care for the same reason: an order counts only if made by day 3.
- **The "do not resuscitate" order is a doctors' and family's decision.** The tool partly picks up their judgement that the patient was unlikely to recover, and the order can itself affect treatment. A low number must never be used to justify such an order or less care.
- **The data is old.** The source notes say deaths were tracked up to the end of 1994. Treatments have changed, so today's chances could well differ.
- **It only fits patients like these:** very ill hospital patients, still alive on day 3, with one of the eight illness types in the file. It says nothing reliable about healthy people or other illnesses.
- **It is weaker for some groups.** It is less good at telling patients apart within heart failure, and within multiple organ failure with cancer (AUC about 0.71).
- **I did not use race or income.** I did check results by race; some groups are too small to judge.
- **Blank cells are allowed,** but the more that is blank, especially the severity score, the less you should rely on the answer. My test figures reflect the amount of blanks in your file, not emptier records. A completely blank patient still gets a number (about 0.24), which means nothing.
- It has not been tested at another hospital or checked by a medical expert.

## Files
`predict.py`, `features.py` and `model.joblib` must stay together. `train.py` repeats the testing and rebuilds the model.
