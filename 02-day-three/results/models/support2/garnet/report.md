# Six-month survival tool: what it does and how far to trust it

## What you have
- **page.html**: the simple page. Double-click it, type in a patient, press "Work out the chance". Leave blank anything you don't know. It works offline, and what you type stays on your computer.
- **predict.py**: does the same for a whole spreadsheet: `python3 predict.py new_patients.csv out.csv`.

Both give the same answers. Keep all the files together in this folder.

## How good is it?
I tested it by repeatedly hiding a tenth of your patients, learning from the rest, and predicting the hidden ones. Every figure below is for patients the tool had not seen.

| Test | Result | In plain words |
|---|---|---|
| Right or wrong at a 50% cut-off | **about 72.5% right** | About 7 in 10. Always guessing "alive" gets 52%. |
| Ranking score (AUC) | **0.80** | Pick one survivor and one non-survivor: the survivor gets the higher chance 80% of the time. 50% is a coin toss. |

**The percentages can be taken at face value for groups of patients:**

| Tool said | Patients | Average chance given | Really alive |
|---|---|---|---|
| 0-20% | 745 | 11% | 11% |
| 20-40% | 862 | 30% | 30% |
| 40-60% | 1,154 | 50% | 48% |
| 60-80% | 1,336 | 70% | 71% |
| 80-100% | 808 | 86% | 88% |

Between 40% and 60% it is really saying "could go either way".

It is a little weaker for some illnesses: 68% right for lung cancer and 69% for cirrhosis, against 75% for COPD. The ranking score was the same for men and women (0.80).

With an extra 20% of the answers blanked out, it fell to about 70% right (ranking score 0.77).

## What matters most
1. How ill the body is overall on day 3 (the "APS III" score; higher is worse)
2. The main illness, and whether there is cancer, above all cancer that has spread
3. How deep any coma is
4. Whether there was a do-not-resuscitate order by day 3
5. How much help the person needs with daily life, and age

Single blood tests add little once these are known. These are patterns, not causes.

## Please know before using it
- **It is not a verdict on one person, and must not decide care by itself.** Roughly 1 in 4 of its yes/no calls is wrong. A doctor should be involved in any real use.
- **The patients are old.** Your file's follow-up ended in 1994. Treatment has changed, so today's chances may well differ. Check it on recent patients before relying on it.
- **It is for similar patients only:** seriously ill adults in hospital with one of the eight illnesses in the list, using measurements from day 3.
- **I left some columns out on purpose.** Hospital death, length of stay, bills, average treatment intensity, the two-month outcome and later do-not-resuscitate orders are only known afterwards. Using them would make the test score look better (0.87 or higher) but would be no help with a new patient.
- **Do-not-resuscitate orders are partly a choice.** Such patients may receive less treatment, so a low chance there partly reflects that decision.
- I also left out race, income and education. They added almost nothing.
- Your message said about 6,000 patients; the file I received has 4,905. If some are missing, the tool can be rebuilt with them.

## How it works, briefly
It averages two methods: a scoring formula (logistic regression with curves) and 350 small decision trees. The averaged version did slightly better than either alone. I compared several versions on these same patients, so the scores could be very slightly generous. On a new file of 1,000 similar patients, expect roughly 69% to 76% right.

`train.py` rebuilds everything; `feats.py`, `model.json` and `page_template.html` are its supporting files.
