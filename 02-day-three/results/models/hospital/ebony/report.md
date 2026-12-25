# Six-month survival tool

## What you have
- **patient_page.html**: double-click to open it in a web browser. Type in a patient and it shows the chance they are alive six months after arrival. It works offline, and nothing typed is sent anywhere.
- **predict.py**: scores a whole spreadsheet at once: `python3 predict.py new_patients.csv out.csv`.

It is meant for a patient **on day 3 of the stay**, because it uses day-3 observations and blood tests.

## How accurate it is
I tested it on patients it had not learned from (each of the 6,000 held back in turn, repeated five times).

| Question | Result |
|---|---|
| Take one survivor and one non-survivor: how often does the survivor get the higher score? | 83 times in 100 |
| Calling "alive" when the score is 50% or more: how often is that right? | about 75 in 100 (guessing gets about 50) |
| Learning from earlier patients, testing on the latest 1,200 (from June 2023) | 83 and 74 in 100 |

So **about 1 call in 4 is wrong** at the 50% line. On new patients from the same hospital I expect about the same or slightly worse.

The percentages themselves match what happened well:

| Tool said | Patients | Actually alive |
|---|---|---|
| under 10% | 646 | 3% |
| 20 to 30% | 584 | 27% |
| 40 to 50% | 528 | 44% |
| 60 to 70% | 606 | 64% |
| 80 to 90% | 743 | 87% |
| 90% or more | 489 | 94% |

It is somewhat less good at telling patients apart when the main problem is major bleeding or kidney failure (about 79 in 100), and among people aged 60 to 80 (78 to 79).

## Which method, and why
I compared several methods, from a simple weighted score (logistic regression) to more elaborate machine learning (boosted trees, random forests, a small neural network and combinations of them). The simple one was as good as any, so I used it. It is also easier to check and runs inside a single web page.

## Before you use it
1. **It is not a decision maker.** A 10% score still means about 1 in 10 such patients lives. It should not by itself be used to limit or withdraw treatment.
2. **It learned from what happened under the care given.** That includes decisions to focus on comfort. A low score may partly reflect such decisions, and acting on it could make it come true.
3. **The reasons it lists are not causes.** Patients seen by palliative care or given a feeding tube died more often, probably because they were sicker. This does not show that either one does harm.
4. **Fill in as much as you can.** Blank boxes are filled with typical values. In testing, leaving out all blood tests or all observations for everyone lowered the 83 to about 81 or 82. That does not show how far one patient's number can move when a key item is missing: it can move a lot.
5. **One source of patients.** I assume the spreadsheet comes from one hospital or group. It has not been tested elsewhere, and arrivals run from January 2021 to January 2024, so check it against recent patients before relying on it.
6. **Check your spreadsheet's dates.** Some "last news" dates (85) and death dates (3) are later than 25 December 2026, which was the date on the computer I used. This does not change who was alive at six months if the dates are only slightly wrong, but find out why.
7. **Units.** Enter values in the same units as your spreadsheet. The "most patients" hint under each box helps catch mistakes. The page refuses values outside anything seen before.
8. **Rules.** A tool used to guide patient care may count as a medical device where you are. Ask your hospital's clinical safety or governance team first.

## Checks and files
The page and predict.py give the same numbers. I viewed the page in Chrome on this computer; while running, Chrome tried on its own to contact a Google update server, which was blocked. No patient data was involved in that attempt as far as I can tell (the test page held a made-up patient).

`train.py` rebuilds the model and the page and prints the test results. It uses `feats.py`, `model.py`, `page_template.html` and `patients.csv`. `predict.py` needs `model.json`, `model.py` and `feats.py`.
