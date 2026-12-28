# Six-month survival tool: short report

**The tool works reasonably well, but it is wrong for about 1 patient in 4.** Its percentages are trustworthy as averages over groups of similar patients. They are not a verdict on any one patient, and it should not decide anyone's treatment on its own.

## What you have

- **page.html** is the page for typing in a patient. Double-click it and it opens in your web browser. It needs no internet, and nothing you type leaves your computer. Leave a box alone if you don't know the answer.
- **predict.py** does the same for a whole spreadsheet: `python3 predict.py new_patients.csv out.csv`.
- The other files (`model.json`, `train.py`, `make_page.py`) belong to the tool. Keep `model.json` next to `predict.py`.

## How accurate it is

I built the tool on the 4,800 patients who arrived first. I then tested it once on the 1,200 who arrived last (June 2023 onwards), whom it had not seen. Exactly half of those 1,200 were alive after six months.

| Test on 1,200 unseen patients | Result |
|---|---|
| Right when it says "more likely alive" or "more likely not" | **75%** (likely range 72-77%); guessing would get 50% |
| Given one patient who lived and one who died, gives the higher chance to the one who lived (called AUC) | **83%** (likely range 81-85%); using age alone gets 70% |
| Of those who were alive, correctly called alive | 77% |
| Of those who had died, correctly called dead | 73% |

The percentages matched what really happened:

| The tool said | Patients | Average chance given | Actually alive |
|---|---|---|---|
| 0-20% | 234 | 10% | 9% |
| 20-40% | 243 | 30% | 28% |
| 40-60% | 217 | 51% | 53% |
| 60-80% | 248 | 70% | 69% |
| 80-100% | 258 | 88% | 87% |

After the test I rebuilt the final tool using all 6,000 patients. I expect about the same accuracy on new patients like yours: AUC 0.83 and 74.5% right.

**How it works.** It is a weighted score (logistic regression) of 28 facts about the patient. More complicated methods (boosted trees, curves, a survival-time model, and blends of them) were no better in testing, so I kept the simple one. Age, kidney function, advanced cancer, albumin, breathing rate, and early palliative care or a feeding tube weigh most.

**Empty boxes.** The tool fills gaps with a best guess from the other answers. In the test, blanking a further 30% of the answers lowered AUC from 0.83 to 0.82; blanking 80% lowered it to 0.75.

## Before you use it

1. **Only for patients who reach day 3.** Nobody in your spreadsheet died before day 3, and the tool uses day 3 measurements. Do not use it on arrival. The six months are counted from the day of arrival.
2. **Palliative care and feeding tubes lower the chance shown because such patients were sicker, not because the care harms them.** Changing an answer on the page does not show what a treatment would do.
3. **Past decisions are baked in.** If care was limited for some patients because they were expected to die, the tool learned that too. A low number must not become a reason to do less.
4. **It is only tested on your own spreadsheet.** For another hospital, or years later, first compare its answers with what really happened to some patients.
5. **It is weaker for some groups.** With advanced cancer it was right 71% of the time (150 patients). For liver failure it was somewhat hopeful: it said 48% on average and 37% were alive (81 patients, so this may be chance). Where the living situation was missing it was right only 59% of the time (76 patients).
6. **Use the same units as your spreadsheet.** The page warns you if a number is outside the range in your data and then uses the nearest number in range.

## Please check in your spreadsheet

- **Some dates are in the future.** 85 patients have a last-news date after today (25 December 2026), 3 of them a date of death. If dates were shifted for privacy, that is harmless. If not, please find out why.
- **Kidney function looks odd.** 312 of the 470 patients admitted for kidney failure have a day 3 eGFR of 60 or more, which is close to normal. Please check where that column comes from. The tool barely depends on it: with eGFR left blank, the test AUC was still 0.83.
- **How were these 6,000 chosen?** Patient numbers run up to 10,199, and everyone listed as alive was followed for at least 200 days. If patients with short follow-up were left out, the real share alive could be higher than the tool suggests.
