# Six-month survival estimate, made on day 3

## What you have
- **predict.html** - the page for typing in one patient. Double-click it; it opens in a web browser and works without internet. "Fill in an example" shows how it looks.
- **predict.py** - for many patients at once: `python3 predict.py new_patients.csv out.csv`.

The estimate is the average of two standard methods (a logistic regression and a "boosted trees" model). I compared several; this average was among the best, though the differences were small.

## How accurate it is
Tested on 981 patients set aside and not used to build the tested version:

| Measure | Result |
|---|---|
| Right yes/no call (cut at 50%) | 73 out of 100. Always guessing "alive" would get 52. |
| Ranking (AUC): picks the survivor out of one survivor and one non-survivor | 81 times in 100 (0.81) |

A second check over all 4,905 patients (each scored by a model that had not seen them) gave 73 in 100 and 0.81. I compared methods on data that included some of these patients, so expect slightly less on new ones: about **0.80** and **72 to 73 in 100**.

The percentages themselves held up well:

| Model said | Average estimate | Actually alive |
|---|---|---|
| under 20% | 11% | 11% |
| 20-40% | 30% | 28% |
| 40-60% | 50% | 49% |
| 60-80% | 70% | 72% |
| over 80% | 86% | 88% |

**Can you trust it?** As a rough guide to the odds for a group of similar patients, reasonably. As a verdict on one person, no. About 1 call in 4 is wrong, and only about 36 patients in 100 get a clear answer (under 20% or over 80%).

## What matters most
In order: how abnormal the body's measurements are on day 3 (the APS score, by far the largest); whether there is cancer and whether it has spread; a do-not-resuscitate order; depth of coma. Then came whether the patient could answer questions about daily activities, how long they had been in hospital before joining the study, the type of illness, and age. These are patterns, not proof of cause.

## Before you use it
- **Only day-3 information is used.** The file also has length of stay, costs, whether the patient died in hospital, a 2-month status and follow-up time. These are known only later and would make the accuracy look far better than it really is, so they are ignored. A do-not-resuscitate order counts only if it was made by day 3.
- **The do-not-resuscitate order reflects a decision by doctors and family**, not only the illness. It could make a low estimate self-fulfilling. Do not use this tool to decide on treatment.
- **The patients are old data** (follow-up ended in 1994) and were all very ill. Care has changed. Do not expect the numbers to hold for other kinds of patients or for today's hospitals without testing there first.
- **Empty boxes are allowed but cost accuracy.** With about 3 in 10 entries blanked at random in testing, ranking fell from 0.81 to 0.78. The APS score matters most; without it, treat the answer with much more caution. Leaving the daily-activity boxes empty is read as "not asked", which in this data went with worse outcomes.
- Race is in the file but is not used.
- I checked that the page and predict.py give the same numbers. I did not look at the page in a real browser, so check its layout when you first open it.

To rebuild from the spreadsheet: `python3 train.py`, then `python3 build_page.py`.
