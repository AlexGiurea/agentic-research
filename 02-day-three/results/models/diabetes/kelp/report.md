# Who is likely to be back in hospital within 30 days?

## Can you trust it?

**Partly. It is useful for deciding who to look at first, but not for deciding what happens to any one person.** It sorts patients by risk clearly better than chance, but it misses many people who come back, and most people it ranks as high risk do not come back.

## What I built

A small program that reads a spreadsheet laid out like yours and gives each hospital stay a chance, from 0 to 1, of the patient being back within 30 days. For example, 0.25 means "about 25 in 100 patients like this come back".

It learned from your 73,200 hospital stays (51,518 people). About 11 in 100 of those stays were followed by a return within 30 days. To run it:

    python3 predict.py new_patients.csv out.csv

Keep `predict.py`, `model_def.py` and `model.joblib` together in the same folder.

## How good is it?

I kept 20% of the people completely aside, built it on the rest, and then checked it on the 14,730 stays of the people it had never seen.

| Group | How many came back within 30 days |
|---|---|
| Everyone | 11 in 100 |
| The 10% it rated riskiest | 28 in 100 |
| The 10% it rated safest | 4 in 100 |

- **It misses people.** Following up the riskiest 20% would reach about 40% of those who come back. The other 60% would be missed.
- **It sorts moderately well.** Take one patient who came back and one who didn't: it gives the higher risk to the right one about 68 times in 100. A coin flip would manage 50. Just counting last year's hospital stays manages 61.
- **The percentages are realistic.** In each risk group, the predicted chance was close to what actually happened.
- **Ignore "89% accurate".** That is its score if you treat 50% or more as "yes", but saying "nobody comes back" scores the same 89%. Only 6 of the 14,730 stays reached 50%. Use the numbers to rank patients, not as a yes or no.

For new patients I expect about 0.677 on the sorting score (0.5 is a coin flip, 1 is perfect) and 88.9% accuracy. The final version was retrained on all your patients, so that exact version has not been tested separately.

## Before you use it

- **Try it on recent patients from your own hospital first.** The file has no dates and doesn't say which hospitals it covers. If care or patients differ from those in the file, the results could be worse.
- **Use it at discharge, not on arrival.** It relies on things known only at the end of a stay, such as length of stay, diagnoses and where the patient went next.
- **It is weaker for older people.** The sorting score was about 0.64 for people aged 70 and over, against about 0.70 for those aged 50 to 69. Results were similar for men and women, and for Black and white patients. Other groups were too small to judge well.
- **Empty cells are allowed, but they hurt.** With 3 in 10 cells blanked at random, the sorting score fell from 0.68 to 0.64. Try especially to fill in where the patient went after discharge and the number of hospital stays in the past year: return rates in your file differ a lot between those groups.
- **It shows patterns, not causes.** A high number does not say why someone is at risk or what would help. A low number is not a reason to withhold care.
- **"Not back" means "no return on record".** A return that was never recorded would be counted as not coming back.

## Choices I made for you

- **Patients who died in hospital get 0**, because they cannot come back. A 0 there does not mean "healthy". Hospice patients are scored normally.
- **Patient and stay numbers are ignored.** Many people appear several times in your file, so I never tested on someone the program had already learned from. That would have made it look better than it is.
- **Returns after more than 30 days count as "not back within 30 days".**

`train.py` is only needed to rebuild the program. `claim.json` holds the two expected scores above.
