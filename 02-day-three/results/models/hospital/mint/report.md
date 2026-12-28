# Chance of living another six months: what I built and whether to trust it

**Short answer:** Trust it as a rough guide for groups of patients. Do not trust it to decide anything about one person. It gets about 3 in 4 patients right and 1 in 4 wrong.

## What it does
You give it a list of patients in the same layout as your file. For each one it gives a number from 0 to 1. For example, 0.70 means "of 100 patients like this, about 70 are alive six months (182 days) after coming in".

It learned from your 6,000 patients, about half of whom (50.3%) were alive at six months. It uses only what is known by day 3 of the stay. It ignores the patient number, the arrival date, and the death and last-contact dates.

To run it: `python3 predict.py new_patients.csv out.csv`. Keep `model.json` in the same folder.

## How good it is
I tested it on patients it had not seen while learning.

| Test | Result |
|---|---|
| Right side of 50% | about 75 in 100 (guessing gets about 50) |
| Picks the survivor, given one who lived and one who died | about 83 times in 100 |
| Same two tests, learning on 2021-22 and testing on 2023 onwards | 74 and 82 in 100 |

For new patients I expect about **74%** right and **83 in 100** on the survivor test.

The percentages themselves were close to what happened:

| It said | Patients | Actually alive at six months |
|---|---|---|
| under 10% | 658 | 4% |
| 30-40% | 531 | 38% |
| 50-60% | 596 | 55% |
| 70-80% | 673 | 73% |
| over 90% | 514 | 94% |

So numbers near 0 or 1 say a lot. Numbers between about 0.3 and 0.7 mean "could go either way". Even at the extremes, some patients surprise it.

Older age, poor kidney function, fast breathing and pulse, high lactate, confusion, low albumin and advanced cancer lower the chance most.

## What to know before using it
- **Do not use it to decide on treatment, or to stop or withhold care.** It has not been tested in real use. A doctor should be involved in any use with real patients.
- **It shows patterns, not causes.** Patients with a feeding tube or seen by the palliative care team died more often, so the tool lowers their number. That does not mean the tube or the team harmed them. They were probably sicker, and choices about their care may also have affected how long they lived. If your hospital changes who gets these, the numbers may become wrong.
- **Use it on day 3, not at the door.** Nobody in your file died before day 3, so it says nothing about people who die sooner. Fill in the palliative care and feeding tube columns as they stood on day 3, not later.
- **Empty cells are allowed, but cost accuracy.** It fills gaps with a best guess from the rest of that patient's row. With about a third of the cells blanked, it was right 72 times in 100 instead of 74. A completely empty row just gets about 0.5.
- **It only knows patients like yours.** At another hospital, or with a different mix of patients, it should be checked first. It should also be re-checked now and then, because the newest arrivals in your file are from January 2024.

## Please ask whoever made the file
1. **Some dates are in the future.** 85 patients have a date of death or last contact after today (25 December 2026), some as late as November 2027. That cannot be right for real records. The dates may have been shifted for privacy, or the data may be made up or wrong. If the dates are wrong, my results are too.
2. **Are patients missing?** Patient numbers run to about 10,200 but there are 6,000 rows. If some were left out because of what happened to them, the percentages would be off.
3. **When was the dietitian score written down?** The column notes give no day for it. I assumed it is known by day 3. If not, leave it empty; the tool barely needs it.

## For a technical reader
Logistic regression; missing values are handled with a multivariate normal model. More complex models (boosted trees, curves) were no better. 10-fold cross-validation: AUC 0.830, accuracy 0.748, Brier 0.168. Trained on arrivals before 2023 and tested on 2023 onwards: AUC 0.822, accuracy 0.736. Follow-up was complete to 182 days for everyone. `train.py` repeats all of this.
