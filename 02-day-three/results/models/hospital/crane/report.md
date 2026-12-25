# Chance of being alive six months after coming to hospital

## The short version

I built a tool that estimates a patient's chance of being alive six months (182 days) after arrival. It uses what is known by the end of their third day in hospital. On patients it had not seen, it put about **3 out of 4** on the correct side of 50%.

The percentages can be taken at face value for groups of patients: of those given about 75%, about 74% were alive. For a single patient it is a guide, not a verdict.

**To use it:** open `patient_page.html` in any web browser. Type in a patient and the chance appears. It works without internet, and nothing you type leaves the page. Leave anything you don't know empty.

## How good is it?

I tested it in two ways, always on patients left out while the tool was learning.

| Test | Patients | Correct side of 50% | Ranking score* |
|---|---|---|---|
| Learn from arrivals before July 2023, test on later ones | 1,064 | 74.4% | 0.827 |
| Repeatedly leave out a tenth of all patients | 6,000 | 74.9% | 0.832 |

*Also called AUC. Take one patient who lived and one who died: this is how often the tool gives the higher chance to the one who lived. Guessing scores 0.5 and perfect scores 1.

About half of the patients (50.3%) were alive at six months, so always giving the same answer would be right about half the time. On new patients like these I expect about 75% correct and a ranking score of about 0.83. In the later-patients test, the plausible range was 72% to 77% correct.

**Do the percentages mean what they say?** Yes, closely:

| The tool said | Patients | Actually alive at six months |
|---|---|---|
| under 10% | 592 | 3% |
| 10 to 20% | 548 | 15% |
| 20 to 30% | 560 | 25% |
| 30 to 40% | 572 | 33% |
| 40 to 50% | 597 | 45% |
| 50 to 60% | 644 | 55% |
| 60 to 70% | 610 | 65% |
| 70 to 80% | 674 | 74% |
| 80 to 90% | 688 | 85% |
| over 90% | 515 | 94% |

**Where it is wrong:** of 6,000 patients, 811 were given 50% or more but died, and 696 were given less than 50% but lived. Answers between 40% and 60% are close to a coin toss. It was a little weaker for major bleeding (71% correct) and for ages 61 to 70 (71%). It worked equally well for women and men.

## What you should know before using it

1. **Use it at the end of day 3.** Everyone in your spreadsheet was still in hospital on day 3. The tool has not been tested on patients who die or go home sooner, or on the day of arrival.
2. **I left out some columns on purpose.** Where the patient went afterwards, the total bill, the last physiotherapy score, the highest lactate, average nursing hours, antibiotic days, ward changes and the leaving and death dates are only known later. Using the later-known columns (without the dates) raised the test result to about 80% correct, but you would not have them when you need the answer.
3. **Palliative care and feeding tubes count only if they started by day 3.** On the page, answer for what has happened so far. In a spreadsheet, fill in the date as well as "yes".
4. **It must not decide care on its own.** It learned from the care these patients received. If a low number led to less treatment, the number could make itself come true. It also shows patterns, not causes: a feeding tube lowers the estimate because sicker patients get one, not because the tube does harm.
5. **It has only been tested on your own records**, from January 2021 to January 2024. Before using it for real care, have a clinician check it on recent patients, and at any other hospital. Repeat that check from time to time.
6. **More blanks make it less sure.** With an extra fifth of the cells emptied, it was still right about 74% of the time.
7. **One thing to check:** the spreadsheet does not say when the dietitian's first score was given. I assumed it was by day 3. If it is usually later, leave it empty; accuracy barely changes.

## How it works

The tool adds up the effect of each item, using how long each patient lived as well as whether they reached six months. More complicated methods (decision trees, combined methods) were tried and were no better, so I kept the simple one. The strongest signs were age, advanced cancer or liver failure, kidney function, early feeding tube or palliative care, lactate, breathing rate, pulse and albumin.

## Files

- `patient_page.html`: the page for typing in one patient
- `predict.py` and `model.json`: for a whole spreadsheet, run `python3 predict.py new_patients.csv out.csv` (keep the two files together)
- `claim.json`: the accuracy I expect on new patients
- `train.py`, `make_page.py`, `results.json`: for a technical person who wants to rebuild the tool or see all test results
