# Chance of being alive in six months, predicted on day 3

**The tool works, and it is moderately accurate: it is right for about 3 patients in 4.** That makes it useful as one input to a judgement. It is not good enough to decide anything about a single patient on its own.

To use it, double-click `patient_page.html`, type in what you know and press the button. It works without internet, and nothing you type leaves the computer. For many patients at once, run `python3 predict.py new_patients.csv out.csv`.

## How good it is

I tested it on patients it had not seen: I built it on nine tenths of your 6,000 patients, checked it on the remaining tenth, and repeated that until every patient had been checked once.

| Measure | Result |
|---|---|
| Right answer at a 50% cut-off | 74.5% (guessing gives about 50%, because half the patients were alive at six months) |
| Given one patient who lived and one who died, how often the one who lived gets the higher chance (called AUC) | 83% (likely range 82% to 84%) |
| Built only on patients before July 2022, checked on those from 2023 on | 73.5% right, AUC 82% |

On new patients like yours, I expect about 74% right and an AUC of about 83%. It gets a little worse when many boxes are empty: with an extra 30% blanked out, it was 73% right with an AUC of 81%.

**What the mistakes look like.** Of 3,102 patients it expected to live, 809 (26%) died within six months. Of 2,898 it expected to die, 723 (25%) were still alive.

**The percentages can be taken at face value for groups.** This is how many were really alive:

| The tool said | Patients | Average chance given | Really alive |
|---|---|---|---|
| under 10% | 659 | 5% | 4% |
| 20 to 30% | 585 | 25% | 28% |
| 40 to 50% | 536 | 45% | 47% |
| 60 to 70% | 589 | 65% | 64% |
| 80 to 90% | 745 | 85% | 85% |
| over 90% | 498 | 94% | 94% |

A result between about 30% and 70% means "uncertain". It is weakest for major bleeding, kidney failure and planned arrivals (71 to 72% right).

## What I built

It is a weighted score (logistic regression) using 27 facts known by day 3. More complicated methods (boosted trees) were no better, so I kept the simple one. Age and kidney function (eGFR) count most, then advanced cancer, an early feeding tube, early palliative care, breathing rate, lactate and albumin. An empty box is estimated from the patient's other answers.

## What I left out, and why

Many columns in your spreadsheet are only known after day 3. Using them would make the test look better (AUC about 88%) but the tool would fail in real use.

- **Not used:** highest lactate, antibiotic days, nursing hours, last physiotherapy score, ward changes, cost, where the patient went, and the end-of-stay, death and last-contact dates.
- **Palliative care and feeding tube:** these count only if the date is on day 1, 2 or 3. For 1,034 of the 1,528 palliative care patients, and 798 of the 1,376 feeding tube patients, it happened later, so the tool treats them as "not yet". In a file for `predict.py`, always fill in the arrival date and these dates. On the page, answer "yes" only if it has already happened.
- **Dietitian score:** the spreadsheet does not say which day it was entered, so it may come after day 3. It did not improve the results.

## Before you use it

1. **It is not a treatment guide.** It describes what happened to past patients under the care they received. For example, a feeding tube goes with a lower chance because sicker patients get one, not because it does harm. Do not use a low number to withhold care.
2. **It has only been tested on your own spreadsheet** (arrivals January 2021 to early January 2024). Check it on recent patients first, and before using it in another hospital.
3. **It is only for patients still in hospital on day 3.** Everyone in your spreadsheet stayed at least until the day after day 3, so patients who died or went home sooner are not covered.
4. **Please have someone check the kidney function column.** Patients admitted for kidney failure have the same average eGFR (70) as everyone else (71), which is surprising. This is one of the two most important facts, so a recording problem there would matter.
5. **Use the same units as the spreadsheet.** Haemoglobin and albumin are in g/L; the units for lactate, CRP and troponin are not stated. The page warns you when a number is outside the range seen before.

"Six months" means 182 days after arrival. Every patient in the spreadsheet either died or was followed for longer than that, so no outcome had to be guessed.

## Files

- `patient_page.html`: the page to type a patient into
- `predict.py` and `model.json`: the tool for whole files (keep them together)
- `claim.json`: the accuracy I expect on new patients
- `train.py` and `make_page.py`: rebuild the model and the page, for a technical colleague
