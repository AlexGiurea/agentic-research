# How likely is a patient to be alive in six months?

## The short answer
I built a tool that gives each patient a chance, from 0 to 1, of being alive six months (182 days) after arrival. It uses only what is known by the end of day 3.

**You can trust it as a rough guide, and more for groups than for one person.** If you turn its answer into a plain yes or no, it is wrong for about 1 patient in 4. It should not decide anyone's treatment on its own.

## How good is it?
I tested it on patients from your file that it had not seen while learning.

- **Right about 74 times out of 100** when forced to say "alive" or "not alive". Guessing would be right about 50 times, because half of the patients in your file died within six months.
- **Ranking:** given one patient who lived and one who died, it gives the higher chance to the right one about 83 times out of 100 (this is the "AUC", 0.83).
- **The percentages mean what they say:**

| The tool said | Average chance given | Actually alive at six months | Patients |
|---|---|---|---|
| under 10% | 5% | 4% | 634 |
| 20-30% | 25% | 27% | 589 |
| 40-50% | 45% | 46% | 525 |
| 60-70% | 65% | 65% | 583 |
| 80-90% | 85% | 86% | 736 |
| over 90% | 94% | 93% | 470 |

Answers near 0 or 1 are fairly safe. Answers between about 0.3 and 0.7 mean "we don't really know", and more than a third of patients fall there. Even above 90%, about 7 in 100 died.

It worked about equally well for women and men. It was a little weaker for major bleeding and planned stays (right about 70 times out of 100). When it learned only from 2021-2022 and was tested on later patients, it was right 73 times out of 100.

## What it looks at
Age, main problem, living situation, illnesses before the stay, and the day 1 and day 3 measurements. Lower chances go mostly with higher age, poor kidney function, advanced cancer, low albumin, fast breathing, and high lactate. These are patterns, not causes: changing one of these numbers would not necessarily change what happens to the patient.

## What I left out on purpose
Some columns are only known after day 3: highest lactate, antibiotic days, nursing hours, last physiotherapy score, ward changes, the bill, where the patient went, and the end-of-stay and death dates. Using some of these made the tool look better (right 80 times out of 100), but that is false: you would not have them on day 3.

- **Palliative care team and feeding tube:** the yes/no columns cover the whole stay, so I ignore them. I use the two *date* columns, and only when the date is on day 1, 2 or 3 (arrival is day 1).
- **Dietitian score:** the file does not say which day it was taken, so I left it out. It would have added almost nothing.

## Before you use it
1. **Who is in your file matters.** Every patient stayed at least until day 3, and everyone without a death date was followed for at least six months. The patient numbers run to about 10,200 but there are only 6,000 rows. If living patients with short follow-up were removed, real survival is higher than in the file and the tool will be **too pessimistic**. Please ask whoever made the file how the patients were chosen.
2. **Some dates look wrong.** 85 patients have a last-contact date later than today (25 December 2026), and 3 of them have a death date in the future. They may have been shifted for privacy. I kept them, since the tool only uses the number of days between dates. Please ask about this too.
3. **Another hospital, or later years, may differ.** I could only test on your own file. Try it on recent patients with known outcomes first, and check again every year.
4. **Fill in the palliative care and feeding tube dates.** A blank date is read as "not by day 3".
5. **Other blanks are allowed.** The tool fills them with a best guess. With an extra 1 in 5 cells blank, it was still right about 74 times out of 100, and its ranking was slightly worse (82 instead of 83). A completely empty row still gets an answer (0.56), which means nothing.
6. **A low number is not a reason to give less care.** The tool learned from what happened under the care people received, including decisions to limit treatment. A doctor should always be part of any decision.

## How to run it
`python3 predict.py new_patients.csv out.csv`

Keep `predict.py`, `features.py` and `model.joblib` together in this folder. `train.py` is only needed to rebuild the tool from new data. The method is a standard one (logistic regression); more complicated ones I tried were no better.
