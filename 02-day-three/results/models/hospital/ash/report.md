# Six-month survival tool

## What you have
- **index.html**: the page where you type in a patient. Double-click it to open it in a web browser. It works without the internet, and what you type stays on your computer.
- **predict.py**: does the same for a whole file of patients: `python3 predict.py new_patients.csv out.csv`
- Both give the chance of being alive six months (182 days) after arriving.

**Use it on day 3 of the stay** (the arrival day is day 1). It only uses what is known by then.

## How good it is
I tested it on patients it had not learned from (repeatedly holding some back).

- **Right about 74 times in 100** when you read "over 50%" as "will be alive" and otherwise "will not". Guessing without any information would be right about 50 times in 100, because about half of these patients were alive at six months.
- **Ranking: 0.83** (the "AUC"). Take one patient who survived and one who did not: the tool gives the survivor the higher chance about 83 times in 100.
- **The percentages match what happened:**

| Tool said | Patients | Actually alive |
|---|---|---|
| 0 to 20% | 1,245 | 10% |
| 20 to 40% | 1,119 | 32% |
| 40 to 60% | 1,152 | 50% |
| 60 to 80% | 1,212 | 69% |
| 80 to 100% | 1,272 | 88% |

It did about as well when trained on earlier patients and tested on the 1,064 who arrived from July 2023. It was similar for men and women, and somewhat weaker for major bleeding and kidney failure (ranking about 0.79).

I compared several methods. A simple one (logistic regression, a weighted score) did as well as or better than the more elaborate ones, so I used it.

## Columns I deliberately left out
Your spreadsheet has information that is only known later: where the patient went (including "died"), the dates of leaving and death, the total bill, days on antibiotics, average nursing hours, the last physiotherapy score, the highest lactate and the number of ward moves.

With these included, the test score rises to about 0.89. **That figure would be false**: on day 3 you do not have this information. If someone shows you a much more accurate tool built from this spreadsheet, ask whether it used these columns.

## Before you use it
- **It is not a basis for decisions about care on its own.** About 1 in 4 of its yes-or-no calls is wrong. A 10% patient can survive: in the test, about 1 in 10 of the lowest group did.
- **It partly reflects what staff already decided.** "Seen by palliative care" and "feeding tube by day 3" lower the estimate. That does not mean either one causes harm; they tend to happen to sicker patients. Never use the number to argue for or against them. If your hospital changes when it does these things, the tool will become less reliable.
- **A low number must not quietly become the reason to do less for someone.** That could make the prediction come true.
- **Only for patients like these:** very sick, still in hospital on day 3. Everyone in your spreadsheet stayed at least three days.
- **Not tested anywhere else.** I do not know how your spreadsheet was collected. Have a clinician check it on new patients before relying on it, and check again every year or so.
- **Missing answers are allowed,** but each is filled with a typical value. With many gaps the number drifts towards the middle and means little.
- The dietitian score is used on the assumption that the "first entry" is made by day 3. The spreadsheet does not say when it was recorded, so please check. It makes very little difference.
- Use the same units as the spreadsheet for blood tests.
- Patient data is sensitive. The page holds only the model's weights and the lowest and highest value seen for each item, not patient records.

## To rebuild it
`python3 train.py` repeats the test and remakes the model and the page (it needs patients.csv, model.py and page_template.html).
