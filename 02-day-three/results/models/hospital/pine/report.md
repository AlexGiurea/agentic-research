# Six-month outlook for hospital patients, predicted on day 3

**The tool works moderately well.** It gives each patient a percentage chance of being alive after six months (182 days). If you turn that into a yes/no answer at 50%, it is right for about 74 of every 100 patients. Guessing would get about 50, because half of your patients were alive at six months.

## How to use it

- **One patient:** double-click `page.html`. It opens in your web browser and works without internet. Type in what you know, leave the rest empty, and the chance appears at the bottom.
- **A whole spreadsheet:** someone comfortable with a computer can run `python3 predict.py new_patients.csv out.csv`.

Both give the same answers (checked on 300 patients). Keep all the files together in this folder.

## How accurate it is

I tested it on patients it had not seen while learning, by repeatedly hiding a fifth of your 6,000 patients.

| Measure | Result |
|---|---|
| Right yes/no answer at 50% | 74.5% (likely range 73.6 to 75.6%) |
| Given one patient who lived and one who died, ranks them correctly (called AUC; 50% is guessing) | 83% (likely range 82 to 84%) |
| Same test, learning from 2021-2022 and predicting patients from 2023 on | 73.4% right, AUC 82% |

For new patients I expect about 74% right and an AUC of about 83%, a little lower if many boxes are empty.

**The percentages can be taken at face value for groups of patients:**

| The tool said | Patients | Actually alive at six months |
|---|---|---|
| 0-10% | 625 | 4% |
| 10-20% | 612 | 15% |
| 20-30% | 573 | 27% |
| 30-40% | 544 | 37% |
| 40-50% | 540 | 46% |
| 50-60% | 601 | 54% |
| 60-70% | 597 | 65% |
| 70-80% | 694 | 74% |
| 80-90% | 746 | 85% |
| 90-100% | 468 | 94% |

Between about 40% and 60%, the tool is really saying "could go either way".
It was right least often for major bleeding (70%) and most often for advanced cancer (78%). It did equally well for women and men.

## What I built

It is a weighted score (logistic regression) of 27 facts about the patient. I also tried more complicated methods; they were no better, so I kept the simple one. The facts that count most are age, kidney function, advanced cancer, a feeding tube or palliative care by day 3, breathing rate, lactate, albumin and pulse. When a box is empty, the tool estimates it from that patient's other values.

## Only what is known by day 3

Several columns are only known later. Using them would make the test look better, but the tool would fail in real use. **I left these out:** highest lactate, days on antibiotics, nursing hours, physiotherapy score (last entry), ward changes, cost, where the patient went, and the date they left. Dates of death and last contact were used only to work out who was alive at six months.

- **Palliative care and feeding tube:** the yes/no columns cover the whole stay, so I used the dates and counted only those on or before day 3. If a spreadsheet says "yes" without a date, the tool treats it as unknown.
- **Dietitian score:** I left it out because nothing says which day it was recorded. Adding it barely helped (AUC up by 0.1 of a percentage point), so you lose almost nothing.

## Before you use it

1. **It is only for patients still in the hospital on day 3.** Everyone in your spreadsheet was alive and in the hospital then. It says nothing about patients who die or go home earlier, or about day 1.
2. **It must not decide care by itself.** It is wrong for about 1 in 4 patients. A low number is not a reason to withhold treatment, and the tool cannot say whether a treatment would help. Palliative care and feeding tubes lower the number because sicker patients get them, not because they cause harm.
3. **It has only been tested on your own spreadsheet.** Another hospital, or changes in care since early 2024 when your data ends, could make it less accurate. Try it alongside normal practice on recent patients first, and have a clinician and whoever approves such tools at your hospital review it.
4. **Use the same units as the spreadsheet.** The page marks a number in red if it is outside anything in your data. Correct typing errors before reading the result.
5. **Please have two things in the spreadsheet checked:**
   - 85 patients have a last-contact date later than today (25 December 2026). They count as alive at six months. If those dates are wrong, some of those answers could be too.
   - Patients admitted for kidney failure have the same kidney function values (eGFR) as everyone else, which is surprising. eGFR is one of the strongest facts in the tool, so confirm that the column is right and really is the day 3 value. Without it the tool is only slightly weaker (AUC about 82%).

## Files

`page.html` (the page), `predict.py`, `model_core.py` and `model.json` (needed for spreadsheets), `claim.json` (expected accuracy). `train.py`, `evaluate.py` and `page_template.html` are for a technical person who wants to rebuild or check the work.
