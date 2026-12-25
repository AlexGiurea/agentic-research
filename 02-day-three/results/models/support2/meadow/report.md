# Six-month survival tool: what it does and how far to trust it

**In short:** the tool gives the chance that a very ill hospital patient is alive after six months. On patients it had not seen, its yes-or-no answer was right about **72 times in 100**. Always guessing "alive" would be right 52 times in 100. Its percentages are fairly reliable for groups of patients, but it cannot tell you what will happen to one person.

## How to use it

- **One patient:** double-click `page.html`. It opens in your web browser and works without internet. Age and main illness are required; leave anything else you don't know blank.
- **Many patients:** run `python3 predict.py new_patients.csv out.csv`. The new file needs the same columns as your spreadsheet.

The page and the command use the same model and gave the same answers when I compared them on 9,810 rows (your patients, once as they are and once with cells blanked). The page doesn't ask for `adlsc`, a calculated column in your file, so its answers can differ slightly, by about 0.6 percentage points on average.

## How good it is

Your file has 4,905 patients (not quite 6,000), and 52% were alive after six months. Nobody dropped out of follow-up before six months, so the true answer is known for everyone.

I repeatedly hid part of the patients, built the tool on the rest, and checked it on the hidden ones.

| Measure | Result | Meaning |
|---|---|---|
| Right yes-or-no answers | 72-73% | Using 50% as the dividing line |
| Ranking score (AUC) | 0.81 | Given one survivor and one non-survivor, it gives the survivor the higher chance 81% of the time. 50% is a coin flip. |

I also set 981 patients aside while choosing the method and checked them once: 72% right, ranking score 0.81 (likely range 0.78 to 0.84).

**Do the percentages mean what they say?** Mostly, yes. The tool is slightly too gloomy at the high end.

| Tool said | Patients | Average chance given | Actually alive |
|---|---|---|---|
| 0-20% | 671 | 11% | 10% |
| 20-40% | 913 | 30% | 28% |
| 40-60% | 1,292 | 50% | 49% |
| 60-80% | 1,429 | 70% | 74% |
| 80-100% | 600 | 85% | 91% |

Answers near 50% mean "can't tell". Yes-or-no answers were least accurate for lung and colon cancer (67-68% right).

## What matters most

From most to least important:

1. The overall severity score (APACHE III)
2. Cancer, especially if it has spread
3. A "do not resuscitate" order
4. How much help the patient needs with daily tasks
5. How deep a coma they are in
6. The main illness

Age matters less than you might expect once these are known. These are patterns, not causes.

## Before you use it

- **Do not use it to decide anyone's care.** It has not been checked at another hospital or by doctors.
- **The patients are old.** Follow-up ended in 1994. Treatment has changed, so the percentages may be wrong for patients today.
- **It is only for similar patients:** seriously ill adults with one of the eight illnesses in the list, described as they were on day 3. Everyone in the file had survived to day 3.
- **"Do not resuscitate" orders partly reflect a doctor's or family's expectations and choices.** A low number must not be used as a reason for such an order.
- **Blank answers make it less accurate.** When I blanked an extra 15% of the cells at random, the ranking score fell from 0.81 to 0.79 and right answers to 71%. The severity score matters most.
- **A blank for the patient's own daily-tasks answer counts as a warning sign,** because in your file it often meant the patient was too ill to be asked. If it is blank for another reason, the result may be too low.
- **Check the units.** Your file didn't list units for the blood tests. I worked out the ones shown on the page from the size of the numbers.
- **Race and income are not used.** Leaving out income did not reduce accuracy. I did not test race as an input. Ranking was about equally good for men and women, and for Black and white patients; the other groups were too small to judge well.

## How it works

It averages four models: one that adds up points for each fact, and three that combine many small yes-or-no rules. Their scores were very close to each other, and the average was slightly better than any one alone. The columns saying whether and when a patient died were used only as the answer to learn from, never as clues.

Files needed by `predict.py`: `scoring.py`, `features.py` and `model.json`. `train.py` rebuilds the model. `page.html` works by itself.
