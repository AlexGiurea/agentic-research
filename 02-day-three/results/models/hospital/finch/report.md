# Six-month survival tool: what it is and how good it is

## What you have
- **page.html**: double-click it to open it in a web browser. Type in what you know about a patient on day 3 and it shows the chance of being alive six months (182 days) after arrival. It works without internet and nothing typed leaves the computer.
- **predict.py**: does the same for a whole spreadsheet: `python3 predict.py new_patients.csv out.csv`

## How good it is
Every figure comes from testing on patients the model had not learned from.

- **Right about 3 times in 4** (74.5%) when "50% or more" is read as "will be alive". About half the patients were alive at six months, so guessing would be right about 50% of the time.
- **Ranking score (AUC) 0.83.** Given one patient who survived and one who did not, it gives the survivor the higher figure 83 times in 100. 50 is a coin toss, 100 is perfect.
- **On later patients:** learning from the earlier three quarters and testing on the last quarter (from April 2023) gave 73.8% and 0.825. I expect about this on new patients from the same hospital.

The percentages can be taken roughly at face value:

| Tool said | Actually alive | Patients |
|---|---|---|
| under 10% | 4% | 670 |
| 20-30% | 27% | 570 |
| 40-50% | 44% | 521 |
| 60-70% | 63% | 599 |
| 80-90% | 85% | 752 |
| over 90% | 94% | 503 |

It is confident (under 15% or over 85%) for only about 3 patients in 10. For the rest the outcome is open. Even "under 15%" patients survived about 7 times in 100.

## Method
I compared several methods, including the more elaborate "machine learning" ones. A simple weighted score (logistic regression) did as well as or better than all of them, so I used it.

## What I deliberately left out
Your spreadsheet contains things nobody knows on day 3: total bill, highest lactate of the whole stay, days of antibiotics, nursing hours, last mobility score, ward moves, where the patient went, and the date they left. Using some of these would have raised the ranking score to about 0.89, but that accuracy would not exist on day 3. Palliative care visits and feeding tubes are counted only if dated day 1, 2 or 3.

## Please read before using it
1. **Do not use it on its own to decide on care.** It describes what happened to past patients under the care they got. It cannot say what would happen if care changed.
2. **Palliative care and feeding tubes** lower the estimate partly because staff give them to patients who are already doing badly. It does not mean they cause harm. Leaving both out lowers the ranking score from 0.83 to 0.82, if you prefer a tool without them.
3. **Self-fulfilling risk:** if a low figure leads to less treatment, the figure can make itself come true.
4. **It has only seen your data** (arrivals January 2021 to January 2024). It has not been tested at another hospital or checked by doctors. Re-check it on recent patients before relying on it, and check whether rules on medical decision software apply to your use.
5. **Fairness:** age and living situation (for example, care home) affect the figure. In these data, average predictions matched actual survival for men and women, each living situation and each main illness. Accuracy is somewhat lower for some groups, such as major bleeding (0.78).
6. **Gaps:** the page waits for 10 items, but 10 is not enough to trust the result. Fill in as much as possible. A blank is filled with a typical value, and I have not measured how much accuracy is lost when important items such as age are blank.
7. **Check two things about your data.** I assumed the dietitian's "first score" is recorded by day 3; if it is often later, tell whoever maintains the tool to remove it. Also, some "date of death or last contact" entries are later than today, which should not be possible. This does not change the six-month result if the dates are only slightly wrong, but it is worth asking about.
