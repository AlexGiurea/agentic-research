# Chance of being alive six months after arrival

## Can you trust it?
**As a rough guide, yes. As a verdict on any one person, no.** It gets the yes/no answer right about 3 times in 4, and wrong about 1 time in 4. Always guessing the same answer would be right about half the time, because about half of these patients were alive at six months.

It should not be used on its own to decide anyone's treatment, or whether to stop it.

## What I built
A program that reads what is known about a patient **by day 3** of the hospital stay and gives a number from 0 to 1. For example, 0.70 means "of 100 patients like this, about 70 were alive six months later".

    python3 predict.py new_patients.csv out.csv

It averages two standard methods, learned from 6,000 patients who arrived between January 2021 and January 2024. It does not use the date of death or date of last news.

## How good it is
These figures come from testing on patients the program had not learned from.

- **Right answer at the 50% line:** about 74%.
- **Ranking:** take one patient who lived and one who did not. It gives the survivor the higher number about 83 times in 100 (this score is called "AUC").
- **Later patients:** when an earlier version of the same two methods learned from 2021-2022 and was tested on 2023 onwards, they did slightly worse (AUC 0.81 to 0.82, right about 73 to 74%).
- **What I expect on new patients from the same hospital(s):** AUC about 0.82, right about 74%.

The numbers mean roughly what they say:

| Program said | Actually alive at six months |
|---|---|
| under 10% | 4% |
| 20-30% | 27% |
| 40-50% | 47% |
| 60-70% | 63% |
| 80-90% | 85% |
| over 90% | 95% |

When it is confident (below 20% or above 80%, about 4 patients in 10) it is right about 9 times in 10. For everyone else it is much less sure, and a number near 50% means "cannot tell".

## What moves the number most
Lower chance: older age, advanced cancer, poorer kidney function, having had a feeding tube or a visit from the palliative care (comfort care) team, faster breathing and pulse on day 3, and confusion. These are patterns, not causes. A feeding tube or a palliative visit does not by itself mean that it shortened anyone's life; they are usually given to people who are already very ill.

## Before you use it
- **Only from day 3.** Every patient it learned from who died did so on day 3 or later. Do not use it on arrival.
- **It partly echoes staff judgement.** The palliative team and feeding tube entries reflect what doctors already thought. If the number then leads to less treatment, it could make its own prediction come true. Without those two entries it is a little worse (AUC about 0.82 instead of 0.83 in the same kind of test).
- **Not tested elsewhere.** I do not know how it does at another hospital, in another country, for patients unlike these (adults aged 32 to 101 with one of eight main problems), or after care or record-keeping changes.
- **Blank cells are allowed, but cost accuracy.** With 30% of entries blanked at random, AUC fell from 0.83 to 0.80. A nearly empty row still gets a number, which means very little.
- **Check for typing mistakes.** It does not warn about impossible values or different units.
- **It is not equally good for everyone.** For example, it was a bit weaker for kidney failure and major bleeding (right about 71%).
- **Before real use,** have a doctor review it, try it on recent patients whose outcome you know, and check that you are allowed to use it for patient care (tools like this are often regulated).
