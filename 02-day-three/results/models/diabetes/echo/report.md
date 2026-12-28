# Who is likely to be back in hospital within 30 days?

## Can you trust it?
**Partly.** It is reasonably good at telling you who is at *higher* risk than others. It is **not** able to tell you whether a particular person will or won't come back. Use it to decide who might deserve an extra follow-up call, not to decide who can safely be left alone or be refused care.

## How good it is
I tested it on patients it had not learned from (73,200 hospital stays, split five ways). About **11 in 100** stays were followed by a return within 30 days.

| If you follow up with... | How many of them really came back | Share of all returns you would reach |
|---|---|---|
| the riskiest 5% | about 31 in 100 | 14% |
| the riskiest 10% | about 26 in 100 | 24% |
| the riskiest 20% | about 22 in 100 | 39% |
| people picked at random | about 11 in 100 | same as the share you pick |

- **Ranking score (AUC): about 0.68 in testing; I expect about 0.67 on new patients.** It means: take one person who came back and one who did not, and the model gives the first the higher number about 2 times in 3. A coin toss scores 0.5, perfect is 1.
- **The percentages are believable on patients like these.** For example, stays it rated around 24% were followed by a return about 24% of the time.
- **Ignore "accuracy: 89%".** It sounds great, but saying "nobody will come back" is also right 89% of the time. Only 48 of 73,200 stays got a risk of 50% or more. If you need a yes/no line, "15% or higher" picks out roughly the riskiest fifth. It will still miss most returns, and most of the people it flags will not come back.

## What I built
Two standard methods (decision trees and a weighted scorecard) whose answers are averaged. It looks at things like earlier hospital visits, where the patient went on leaving, diagnoses, length of stay, age and medicines. It does not use the patient or visit ID numbers. Anyone recorded as having died is given almost zero risk.

## Before you use it
- **Use it when the patient is leaving hospital.** It needs to know things such as where they are going and the final diagnoses.
- **Check where and when the data came from.** The files do not say. If it is old, or from other hospitals than yours, the numbers may be noticeably off. Before relying on it, compare its predictions with what actually happened to some of your own recent patients.
- **Blank cells are allowed**, but the more that is missing, the less the number means. It will still give a number for an almost empty row.
- **It is weaker for some people.** The ranking score was about 0.62-0.66 for patients aged 70 and over, against about 0.67-0.77 for ages 20 to 69. Scores for the race and gender groups were similar or higher than for the whole, except where race was not recorded (0.63). Some groups are small.
- **It uses race, gender, age and type of insurance.** Decide whether that is acceptable for how you plan to use it, especially if it affects who gets extra help.
- **A low number is not an all-clear.** Many returns come from people rated low or middling.
- **Hospice patients** can get a low number for reasons that have nothing to do with being well. Do not use the number for them.
- This is patient information, so keep the files somewhere secure.

## How to run it
    python3 predict.py new_patients.csv out.csv

The new file needs the same column names as `patients.csv` (the `readmitted` column can be left out). The result has one risk per row, in the same order: 0.20 means a 20% chance.
