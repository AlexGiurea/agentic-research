# Chance of being alive in six months

## What I built
A tool that takes what is known about a hospital patient by day 3 and gives the chance, from 0% to 100%, that they are alive 182 days later. It averages four standard prediction methods, which did slightly better together than any one alone in my tests.

To use it, put new patients in a file with the same column headings as `patients.csv` and run:

    python3 predict.py new_patients.csv out.csv

`out.csv` has one chance per patient, in the same order (0.80 means 80%).

## Can you trust it?
**As a rough guide, yes. As the basis for a decision about one person, no.**

I tested it on patients it had not learned from:

- **Calling it at 50%** ("more likely alive" or "more likely not"): right about **72 to 73 times in 100**. Always guessing "alive" would be right 52 times in 100.
- **Ranking two patients**, one who survived six months and one who did not: it gives the survivor the higher chance about **80 or 81 times in 100** (this score is called AUC; 50 is a coin flip, 100 is perfect).
- **Whether the percentages mean what they say**, on 981 patients set aside for testing:

| Tool said | Patients | Average it said | Actually alive |
|---|---|---|---|
| 0-20% | 139 | 12% | 9% |
| 20-40% | 216 | 30% | 31% |
| 40-60% | 224 | 51% | 52% |
| 60-80% | 245 | 70% | 73% |
| 80-100% | 157 | 86% | 87% |

So when it says 30%, about 3 in 10 such patients were alive. A low number is not zero: about 9 in 100 of those rated under 20% were still alive after six months.

On new patients from the same kind of hospitals and period, I expect about 0.805 AUC and 72.5% right.

## What it leans on most
The day-3 severity score (`aps`), whether there is cancer and whether it has spread (`ca`), how deep any coma is (`scoma`), do-not-resuscitate orders, how well the person managed daily activities, how long they had been in hospital before joining, and age.

## Things to know before using it
- **It is weaker for some illnesses.** In the test group it ranked patients less well for colon cancer (0.69) and heart failure (0.70) than overall (0.81). Those groups are small, so these figures are rough.
- **Empty cells are allowed but cost accuracy.** With random cells blanked, it was right about 72 in 100 with 10% empty, 70 with 30% empty and 65 with 60% empty. A nearly empty row gets an answer close to 50%, which means "I don't know". Losing key items such as the severity score could hurt more than random blanks.
- **I deliberately left out columns that are only known later**, such as length of stay, total costs, death in hospital and the two-month follow-up result. Using them would make the test scores look far better and the tool useless on day 3. A do-not-resuscitate order counts only if written by day 3.
- **I assumed** the daily-activity, education and income answers are available by day 3. If in practice they arrive later, leave them empty.
- **Do-not-resuscitate orders need care.** The tool gives lower chances to people with one. That reflects who gets such orders and possibly how they are then treated. A low number must not be used as a reason to issue one or to withhold treatment.
- **The data is old.** Follow-up in these records ends in 1994. Treatment has changed since, so today's survival may differ.
- **It only fits patients like these:** seriously ill hospital patients with the eight illness groups in the file, still alive on day 3. It was not tested on any other hospital or group.

## Files
`predict.py` (run this), `features.py` and `model.joblib` (needed by it), `train.py` (needed by it too; run on its own it rebuilds the model and reprints the test results).
