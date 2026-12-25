# Will this patient be alive in six months?

## Can you trust it?
**Partly.** It is good at sorting patients into higher and lower risk, and its percentages are realistic across groups of patients. It is often wrong about a single person: used as a plain yes/no, it is right about **73 times out of 100**. Use it as one piece of information next to a doctor's judgement. Never use it alone to decide on care.

## What I built
A small program that reads a spreadsheet of patients and gives each one a chance (0 to 1) of being alive after six months (182 days). It learned from your 4,905 patients, 52% of whom were alive at that point.

    python3 predict.py new_patients.csv out.csv

The new file needs the same columns as yours. Cells can be empty, but the more you fill in, the better it does.

## How good it is
I tested it by hiding some patients, learning from the rest, and then predicting the hidden ones, until every patient had been predicted once.

- **Right or wrong at a 50% cut-off:** about 73% right. Always guessing "alive" would get 52%.
- **Sorting:** given one patient who lived and one who died, it gives the survivor the higher chance about **80 times out of 100** (a coin flip is 50).
- **Are the percentages honest?** Yes, closely:

| It said about | Patients | Actually alive |
|---|---|---|
| 15% | 456 | 13% |
| 35% | 478 | 36% |
| 55% | 623 | 54% |
| 75% | 656 | 73% |
| 85% | 696 | 89% |

So "75%" means that about 1 in 4 such patients still died. Answers between 40% and 60% are close to "can't tell".

It worked about equally well for men and women. It is weaker at sorting patients within heart failure and within organ failure with cancer (about 71 out of 100). There were too few Asian, Hispanic and "other" patients to say much about them. When I blanked an extra 15% of cells, it was right about 71% of the time.

## What matters most
Most important first:
1. **How sick the body is on day 3** (the "aps" score), by far the biggest.
2. **Cancer**, especially if it has spread.
3. **A do-not-resuscitate order by day 3.**
4. **How deep a coma is.**
5. The main illness, needing help with daily activities, and age.

These are patterns, not causes. For example, a do-not-resuscitate order does not itself shorten life; it is mostly a sign of how ill someone already is.

## What I left out on purpose
You asked for a day-3 prediction, so I did not use columns that are only known later: whether and when the patient died, length of stay, hospital costs, care intensity (averaged up to day 25), and the two-month follow-up. Do-not-resuscitate orders count only if made by day 3. Using these would make the test score look better, but the tool would fail on real new patients.

I also left out race, income and education.

## Before you use it
- **The data is old.** The notes mention follow-up to the end of 1994. Care has changed, so today's percentages could be off. It should be checked on recent patients before any real use.
- It only fits patients like these: seriously ill adults in hospital with one of the eight illnesses in your file, still in hospital on day 3.
- The score for daily activities (`adlsc`) was partly estimated by whoever made the file, and some of the interviews behind it may have happened a little after day 3. It adds only a little to the result.
- My test used patients from the same file. A different hospital could give worse results.

Files: `predict.py` (the tool), `model.joblib` (what it learned; keep it in the same folder), `train.py` (how it was built and tested), `claim.json` (the accuracy I expect).
