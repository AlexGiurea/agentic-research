# Six-month survival estimate: what you have and how far to trust it

## What I built
- **page.html**: double-click it, type in a patient, press Estimate. It works offline and sends nothing anywhere. Age and main illness are required; anything else can be left blank.
- **predict.py**: does the same for a whole spreadsheet (`python3 predict.py new_patients.csv out.csv`). Keep it in this folder with its other files.

It gives the chance of being alive 182 days after entering the study, judged on day 3. It only uses things known by day 3. Bills, length of stay, what happened in hospital and later follow-up are left out, because using them would make the tool look far better than it could be in real use. The answer is the average of three standard methods.

Your file has 4,905 patients (you mentioned about 6,000, so check whether some are missing from it).

## How accurate it is
I set aside 981 patients, built the tool from the other 3,924, then tested it on the 981.

| Measure | Result |
|---|---|
| Right "alive or not" call (50% cut-off) | **73 in 100** (likely range 71 to 76) |
| For comparison: always guessing "alive" | 52 in 100 |
| Picks the survivor, given one patient who survived and one who did not (called AUC) | **81 in 100** (likely range 79 to 84) |

Repeated testing within the other patients gave about 80 and 73, so **expect about 80 (AUC) and 73 (accuracy) on new, similar patients**. The finished tool was then rebuilt using all 4,905.

**Do the percentages mean what they say?** Mostly yes:

| Tool said | Patients | Average estimate | Actually alive |
|---|---|---|---|
| 0-20% | 153 | 12% | 8% |
| 20-40% | 200 | 30% | 31% |
| 40-60% | 213 | 51% | 51% |
| 60-80% | 261 | 70% | 73% |
| 80-100% | 154 | 86% | 88% |

## What matters most
In order of how much the tool relies on it:
1. How disturbed the body's functions are on day 3 (the APS score, which is calculated from vital signs and blood tests)
2. Cancer, especially if it has spread
3. Whether there is a do-not-resuscitate order
4. How much help the patient needs with daily activities
5. Depth of coma
6. Type of main illness
7. Age

Individual blood tests add less, largely because the APS score already sums many of them up. This shows what the tool uses, not what causes death.

## Before you use it
- **It is not good enough to decide anyone's care.** About 1 call in 4 is wrong. A 70% means roughly 7 of 10 similar patients lived; it cannot say which.
- **The data are old** (deaths recorded up to the end of 1994) and come from very ill hospital patients. Treatment has changed. I have not tested it on any other hospital or period.
- **Do-not-resuscitate orders are a doctors' and families' decision**, partly based on how likely death seems, and may change the care given. The tool can therefore echo that judgement. Without this item it was only slightly less accurate (about 79 instead of 80).
- **Blanks cost accuracy.** With an extra 30% of entries erased at random, the test fell to 77 (AUC) and 70 in 100 correct.
- **It is weaker for some illnesses.** For heart failure (CHF) and colon cancer the AUC was about 70. These groups are small, so those figures are rough.
- **Use the same units as the page shows.** A wrong unit gives a wrong answer without necessarily any warning.
- Race, income and schooling are not used.
- The APS and coma scores have to be worked out by clinical staff; the tool does not calculate them.

To rebuild and retest: `python3 train.py`, then `python3 build_page.py`.
