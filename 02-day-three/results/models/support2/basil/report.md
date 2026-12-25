# Chance of being alive in six months: what I built and how far to trust it

**In short:** the tool gives a percentage for each patient. On patients it had not seen, it was right about **73 times out of 100** when asked "more likely alive or not?". Always guessing "alive" would be right 52 times out of 100. It is useful for describing groups of patients, but not reliable enough to decide anything about one person's care.

## How to use it
- **One patient:** double-click `page.html`. It opens in your browser and works without internet. Type what you know and leave the rest empty. Illness and age are required.
- **A whole spreadsheet:** run `python3 predict.py new_patients.csv out.csv`.

## How accurate it is
I tested it by repeatedly hiding one fifth of the patients, learning from the rest, and then checking the hidden ones.

| Test | Result |
|---|---|
| Right at a 50% cut-off | about 73% |
| Ranking score (AUC: 0.5 is a coin flip, 1.0 is perfect) | about 0.80 |

The AUC means that if you pick one patient who lived and one who died, the tool gives the higher chance to the one who lived about 80 times out of 100.

Of the 4,905 patients:

| | Really alive | Really died |
|---|---|---|
| Tool said "more likely alive" | 1,940 | 717 |
| Tool said "more likely not" | 612 | 1,636 |

**The percentages can be taken roughly at face value:**

| Tool said | Patients | Really alive |
|---|---|---|
| 0-10% | 275 | 5% |
| 10-20% | 495 | 13% |
| 20-30% | 441 | 27% |
| 30-40% | 496 | 37% |
| 40-50% | 541 | 44% |
| 50-60% | 515 | 53% |
| 60-70% | 606 | 67% |
| 70-80% | 611 | 73% |
| 80-90% | 747 | 87% |
| 90-100% | 178 | 93% |

**Fewer answers make it weaker:**

| What is left out | Right | AUC |
|---|---|---|
| Nothing (the spreadsheet as it is, gaps included) | 73% | 0.81 |
| The do-not-resuscitate answer | 72% | 0.79 |
| The APS severity score | 71% | 0.78 |
| Everything except age, sex, illness, cancer, other conditions and the do-not-resuscitate answer | 66% | 0.71 |

It is least often right for lung cancer (67%). It ranks patients least well in heart failure and in organ failure with cancer (AUC 0.71). It did about equally well for men and women.

## What matters most
In order: the APS severity score (how abnormal the body's measurements are), a do-not-resuscitate order by day 3, whether there is cancer and whether it has spread, the main illness, how deep any coma is, how much help the patient needs with daily tasks, and age. These are links, not causes.

## What to know before using it
- **Only day-3 information is used.** The spreadsheet also has columns filled in later: hospital death, length of stay, costs, average treatment intensity up to day 25, and the two-month check. Using them would make the tool look better than it could be on day 3, so I left them out. A do-not-resuscitate order counts only if it was written by day 3.
- **Day 3 means the third day of the study, counting the day of entry as day 1.** The file does not spell this out. I worked it out from how the dates are recorded.
- **Everyone in the file survived to at least day 3**, and all have one of eight illnesses. Don't use it for other patients.
- **The data is old.** The follow-up ends in 1994, and care has changed. Today's chances may differ, so it needs testing on recent patients before any real use.
- **A do-not-resuscitate order partly reflects a choice about care.** A low percentage must not become a reason to give less care.
- I left out race, income and education. I also skipped a "calibrated" daily-tasks column that is partly estimated. Dropping that column did not lower the accuracy.
- The file has 4,905 patients, not about 6,000. Check whether some rows are missing.

## How it works
It combines 1,200 small decision trees (a method called gradient boosting). I also tried a simpler formula-based method, which did slightly worse (AUC 0.797 against 0.803). The trees were also trained on copies of patients with answers removed, so that they cope with gaps. The page and `predict.py` give the same answers. `train.py` rebuilds everything, and `python3 train.py --test` repeats the accuracy test.
