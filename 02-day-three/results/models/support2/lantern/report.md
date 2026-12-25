# Six-month survival tool

## What you have
- `page.html`: double-click it, type in a patient, read the percentage. It works offline and nothing is sent anywhere.
- `predict.py`: scores a whole spreadsheet (`python3 predict.py new_patients.csv out.csv`).

It averages three methods (a simple statistical formula and two "decision tree" models), which did slightly better together than any one alone.

## How accurate it is
I set aside 1,000 patients, built the tool on the other 3,905, then tested it on those 1,000.

- **Right about 73 times in 100** when "50% or more" means "will be alive" (likely range 70 to 76). Always guessing "alive" would be right 52 times in 100.
- **Ranking score (AUC) 0.81** (likely range 0.79 to 0.84): given one patient who survived and one who did not, it rates the survivor higher about 81 times in 100. 0.5 is coin-flipping, 1.0 is perfect.
- On new patients like these I expect about **0.80 and 73 in 100**.

The percentages also held up:

| Tool said | Patients | Average estimate | Actually alive |
|---|---|---|---|
| 0-20% | 167 | 12% | 10% |
| 20-40% | 204 | 30% | 31% |
| 40-60% | 203 | 50% | 52% |
| 60-80% | 243 | 70% | 71% |
| 80-100% | 183 | 87% | 89% |

The final tool was then rebuilt using all 4,905 patients.

## What matters most
The severity score (APS), then whether cancer has spread, a do-not-resuscitate order, help needed with daily activities, the coma score and the type of illness. Age matters less than you might expect. These are patterns, not proof of cause.

## Before you use it
- **About 1 in 4 yes-or-no calls will be wrong.** A 20% patient can survive. Do not use it on its own to decide anyone's care.
- **Your file has 4,905 patients, not about 6,000.** Please check whether some are missing.
- **Only for patients like these:** very ill hospital patients, assessed on day 3. The column notes show follow-up ending in 1994, so treatment has changed. Check it on recent local patients before relying on it.
- **Missing information hurts a lot.** With only age, sex, illness and cancer status, it was right only 61 times in 100.
- **The do-not-resuscitate order is a doctor's judgement** that the patient is very sick (and may affect treatment), so the tool partly repeats that judgement. Without it, accuracy was about 70 in 100.
- The columns for death and days of follow-up are only used as the answer to learn from, never to make a prediction.
- `page.html` contains the model, not the patient rows. Still, ask whoever owns the data before passing it on.
