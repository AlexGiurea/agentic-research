# Chance of being alive after six months, judged on day 3

## The short version

The tool gives each new patient a percentage for being alive six months (182 days) after they came in. It uses only what is known by the end of day 3.

- **The percentages can be trusted for groups of patients.** Of every 100 patients given about 70%, about 70 were alive after six months.
- **It is far from certain for one person.** Used as a plain yes or no, it is right about 3 times in 4. About half of your patients were alive at six months, so guessing would be right about 1 time in 2.
- **Use it to support a conversation or a second look.** It should not decide alone who gets or does not get treatment.

## What matters most

The figures show how much the chance changes on average when only that one thing is different. "Points" are percentage points: going from 60% to 50% is a drop of 10 points.

| What is known by day 3 | Effect on the chance of being alive |
|---|---|
| **Kidney function (eGFR)**: poor (35) instead of good (105) | about 22 points lower |
| **Main illness**: advanced cancer instead of pneumonia | about 22 points lower |
| **Main illness**: liver failure instead of pneumonia | about 13 points lower |
| **Feeding tube** placed by day 3 | about 19 points lower |
| **Palliative care team** seen by day 3 | about 18 points lower |
| **Age**: 80 instead of 60 | about 14 points lower |
| **Breathing on day 3**: fast (26 a minute) instead of calm (14) | about 9 points lower |
| **Pulse on day 3**: fast (110) instead of calm (71) | about 8 points lower |
| **Lactate** (a blood sign of the body struggling): 2.9 instead of 0.9 | about 8 points lower |
| **Albumin** (a blood protein): low (25) instead of normal (37) | about 8 points lower |
| **Confused** on day 3 | about 6 points lower |
| **Fever** on two days instead of none | about 5 points lower |
| **Could walk without help** before the stay | about 5 points higher |

Smaller effects come from blood pressure, CRP, troponin, falls, oxygen support, living in a care home and the number of long-term illnesses. Being a man or a woman made almost no difference.

**These are signs, not causes.** A feeding tube or a palliative care visit does not shorten life in this tool's view. They are given to people who are already very ill. Never withhold either one to "improve" the percentage.

## How good it is

I built it from your 6,000 patients (January 2021 to January 2024). I tested it on patients that were kept hidden while it was learning.

| The tool said | Patients | Average percentage given | Really alive at six months |
|---|---|---|---|
| under 20% | 1,251 | 10% | 9% |
| 20 to 40% | 1,119 | 30% | 32% |
| 40 to 60% | 1,119 | 51% | 50% |
| 60 to 80% | 1,250 | 70% | 69% |
| 80% or more | 1,261 | 88% | 88% |

- Take one patient who lived and one who died. The tool gives the higher percentage to the right one about 83 times in 100 (this is the "AUC"). Age alone manages 69.
- When it learned from the first 4,500 patients and was tested on the latest 1,500, it did slightly worse: 82 in 100, and right 73% of the time.
- On new patients I expect about 83 in 100, and right about 74 to 75% of the time.
- **Between 40% and 60%, read the answer as "we do not know".** There it is hardly better than a coin toss.

## Before you use it

1. **Use it on day 3, not earlier.** Day 1 is the day of arrival. Everyone in your list was still in hospital and alive until at least the day after day 3, so it says nothing about people who die or go home sooner.
2. **I left out information that comes later**, even though it would make the tool look better: where the patient went, total cost, days on antibiotics, nursing hours, ward changes, highest lactate and the last physiotherapy score. On day 3 you would not have the final values.
3. **The palliative care and feeding tube dates count only if they are on or before day 3.** Please fill in the dates; "yes" without a date is ignored, because it may have happened later. The arrival date is needed too.
4. **The dietitian score was left out.** Your notes do not say on which day it was first recorded. In my test it added almost nothing.
5. **Empty cells are fine.** The tool fills them with a sensible estimate, but the more that is missing, the less sure the answer. Age, main illness and arrival date matter most.
6. **Please have someone check the kidney numbers.** Patients in for kidney failure have the same average eGFR (about 70) as everyone else, which is surprising. Because eGFR counts heavily, ask whoever keeps the list whether that column is right. Without eGFR the tool is only slightly weaker (82 instead of 83 in 100).
7. **It has only been tested on your own list.** Before using it at another hospital, or for real care decisions, have a doctor and a data specialist compare its percentages with what really happens there.

## How to use it

Keep all the files together in this folder. Save the new patients as a CSV file with the same columns as your list. Someone comfortable with a computer can then type this in the folder:

    python3 predict.py new_patients.csv out.csv

`out.csv` has one number per patient, in the same order. Multiply by 100 for the percentage: 0.72 means a 72% chance of being alive after six months.

*For a technical reader: regularised logistic regression with model-based filling of empty cells; 10-fold cross-validated AUC 0.829 (95% interval about 0.82 to 0.84), accuracy 0.747, Brier score 0.169. Boosted trees and curved or interaction terms did not do better. `train.py` rebuilds the model.*
