# Six-month survival tool: what it does and how good it is

**The tool gives the chance that a patient is alive six months (182 days) after arrival. In testing it put 74 of every 100 patients on the correct side of 50%.** Half of your patients were alive at six months, so guessing would get about 50 right. It is useful as a second opinion, not for deciding care on its own.

## How to use it

- **One patient:** open `patient_page.html` by double-clicking it. Type in what you know and leave the rest empty. It needs no internet, and nothing you type is sent anywhere.
- **A whole spreadsheet:** someone comfortable with a command line can run `python3 predict.py new_patients.csv out.csv`. Keep `model.json` in the same folder.

**Use it at the end of day 3, for patients still in hospital.** Every patient in your spreadsheet stayed at least three days, so it says nothing reliable about patients who die or go home sooner.

## How good it is

I tested it on patients it had not seen: I hid a fifth of your 6,000 patients, built the tool on the rest, checked it on the hidden ones, and repeated this until every patient had been hidden.

| Question | Result |
|---|---|
| How often is it on the right side of 50%? | 74% (likely range 73.5% to 75.4%) |
| Shown one patient who lived and one who died, how often does it give the one who lived the higher chance? (called AUC) | 83% (likely range 82% to 84%) |
| When it says "alive", how often is that right? | 74% |
| When it says "died", how often is that right? | 75% |

The percentages can be taken at face value:

| The tool said | Patients | Actually alive at six months |
|---|---|---|
| under 20% | 1,241 | 9% |
| 20% to 40% | 1,115 | 32% |
| 40% to 60% | 1,134 | 51% |
| 60% to 80% | 1,290 | 68% |
| over 80% | 1,220 | 89% |

An answer between 40% and 60% means the tool cannot tell. Even at the ends it is wrong for about 1 patient in 10.

- It worked about equally well for women and men. It was a little weaker for major bleeding and kidney failure (71% and 73% right).
- When I built it on the older patients and tested it on the newest 1,500, it was right 73% of the time. Expect 73% to 74% on similar new patients.

## What you should know before using it

1. **I left out some columns on purpose.** Highest lactate, days on antibiotics, nursing hours, last physiotherapy score, ward changes, cost, where the patient went and the leaving date are only complete when the stay is over. Using them raised the test score to 80% right, but you would not have those facts on day 3, so that score would be false comfort.
2. **Palliative care and feeding tubes count only if they started by day 3.** In a spreadsheet the tool reads this from the dates, so fill in the arrival date and those two dates. If it says "yes" with no date, the tool treats the answer as not known.
3. **I also left out the dietitian score.** Your notes do not say on which day it is taken, and it made almost no difference.
4. **Please have someone check the kidney function (eGFR) column.** It is one of the strongest signals, yet patients admitted for kidney failure have the same average value (70) as everyone else (71). That is not what I would expect. If the column is wrong or is filled in later than day 3, the tool needs rebuilding. Without it, a similar test version was still about 74% right.
5. **It shows patterns, not causes.** A feeding tube or a palliative care visit lowers the chance because sicker patients get them, not because they do harm. Past deaths may also partly reflect past decisions to limit treatment. Do not use the number alone to give, refuse or stop care.
6. **It only knows your spreadsheet.** The patients arrived from 2021 to early 2024. Before real use, check it on recent patients, and at any other hospital check it there first. Ask your hospital what approval is needed.
7. **Empty boxes are allowed, but make the answer less sure.** The tool fills gaps with its best estimate from the other answers. Numbers outside the range in your spreadsheet are pulled to the nearest value seen, and the page warns you. Use the same units as your spreadsheet.

## How it works

It is a weighted score (logistic regression) of 25 facts known by day 3, plus whether palliative care or a feeding tube had started. The strongest are age, main reason for the stay (advanced cancer is worst), kidney function, a feeding tube, palliative care, breathing rate, lactate, albumin and pulse. I also tried more complicated methods. None did better, so I kept the simple one. The page and the spreadsheet tool gave the same answers on 400 test patients.

`train.py` rebuilds `model.json` and repeats the tests. The page holds its own copy of the model, so it would need updating too.
