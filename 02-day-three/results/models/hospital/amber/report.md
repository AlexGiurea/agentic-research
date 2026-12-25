# Chance of being alive six months after arrival, estimated on day 3

## Short answer: can you trust it?
**As a rough guide, yes. As a basis for deciding any one person's care, no.** It gets about 3 in 4 patients right, so about 1 in 4 wrong. It has only been tested on patients from your own file, and should not be used on real decisions until a clinician has reviewed it and it has been checked on new patients.

## What I built
A program (`predict.py`) that takes new patients and gives each one a chance between 0 and 1 of being alive 182 days after arrival. It learned from your 6,000 patients, about half of whom were alive at six months. It uses a standard, simple statistical method (logistic regression), which did at least as well as the more elaborate ones I tried.

    python3 predict.py new_patients.csv out.csv

## How good it is
Each test was on patients the program had not learned from.

- **Right or wrong** (calling "alive" when the chance is 50% or more): about **74 in 100** right. Guessing would get about 50.
- **Ranking:** given one patient who survived and one who did not, it gives the survivor the higher chance about **82 to 83 times in 100** (50 is a coin toss). This is what `claim.json` calls "AUC".
- **Newer patients:** learning from earlier arrivals and testing on the latest quarter (from April 2023) gave 74 in 100 and 82 in 100.
- **Are the percentages honest?** Broadly yes:

| It said about | Actually alive |
|---|---|
| 10% | 10% |
| 30% | 32% |
| 50% | 51% |
| 70% | 68% |
| 88% | 89% |

- **When it is fairly sure** (below 20% or above 80%, about 4 patients in 10), it is right about 9 times in 10. For the rest it is much less certain.
- It is somewhat weaker for some groups, such as major bleeding and kidney failure.

## What you should know before using it
1. **Only information available by day 3 is used.** Your file also has things known only later: total bill, length of stay, where the patient went, highest lactate, days on antibiotics, nursing hours, last physiotherapy score and ward moves. I left them all out. A test that included several of them looked much better (ranking 88 instead of 82 to 83), but that result would be false on day 3.
2. **Palliative care and feeding tube** count only if their date is within days 1 to 3. Include the date and the arrival date for new patients, or they are treated as "no".
3. **These two also reflect staff decisions.** A patient seen by the palliative team gets a lower chance partly because staff already judged them very ill. This does not show that palliative care or feeding tubes shorten life. Never use the number to decide who gets them without clinical judgement.
4. **I assumed the dietitian score is recorded by day 3.** The file says "first entry" but gives no date. Please check. It adds very little either way.
5. **Something odd in the data:** 85 patients have a "last news" date later than today (25 December 2026), up to November 2027. Ask whoever produced the file whether the dates were shifted (for privacy, say) or are wrong. If they are wrong, the results above may be too.
6. **Empty cells are allowed**, but the more that are missing, the less the number means. A completely blank patient still gets a number, and it is worthless.
7. **Other hospitals or later years** may differ. Before relying on it, record its predictions for new patients without acting on them, and compare with what happens six months later.
8. It assumes the patient is alive on day 3 and is like those in the file (adults, with one of the eight listed main problems).

## Files
`predict.py` (run this), `model.py` and `model.joblib` (needed by it), `train.py` (how it was built and tested), `claim.json` (expected performance).
