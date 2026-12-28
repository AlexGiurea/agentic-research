# Chance of being alive after six months

## The short answer

I built a calculator that gives each new patient a percentage chance of being alive six months (182 days) after arrival. It is right about **3 times out of 4** when it has to say "alive" or "not alive". That is useful as a second opinion, but it is not good enough to decide anyone's care on its own.

It is meant to be used **at the end of day 3 in hospital**, and uses only what is known by then.

## What matters most

Most important first. "Alive" means alive after six months. Overall, 50 out of 100 patients were.

| What | What we saw in your list |
|---|---|
| **Age** | Under 60: 73 of 100 alive. 80 and over: 29 of 100. |
| **Kidney function (eGFR), day 3** | Above 90: 81 of 100 alive. 30 or below: 10 of 100. |
| **Main illness** | Advanced cancer (32 of 100) and liver failure (43 of 100) did worst. Major bleeding (59 of 100) did best. |
| **Palliative care team or feeding tube by day 3** | About 24 of 100 alive with either one, against 53 of 100 without. |
| **Blood tests, day 3** | Low albumin, high lactate and high CRP are bad signs. |
| **Pulse, blood pressure and breathing, day 3** | Fast pulse, fast breathing and low blood pressure are bad signs. |
| **Confusion, fever, and health before the stay** | Being confused, having fever, falls, or not walking unaided lower the chance somewhat. |

Sex and weight made almost no difference.

These are **signs, not causes**. For example, a feeding tube is given to people who are already very ill. The table does not show that the tube does harm, or that avoiding it would help.

## How good is it?

I tested it on patients it had not seen while learning (your 6,000 patients, in ten rounds).

- **Right or wrong at a 50% cut-off:** 74 of 100 correct. Always giving the same answer would get about 50.
- **Telling patients apart:** if you pick one patient who lived and one who died, it gives the higher chance to the one who lived about 83 times out of 100 (AUC 0.83).
- **Are the percentages honest?** Yes, on average:

| It said about | Really alive |
|---|---|
| 5% | 4% |
| 25% | 27% |
| 55% | 52% |
| 75% | 75% |
| 94% | 94% |

- **On later patients:** taught only on 2021-2022 and tested on patients from 2023 on, it scored slightly lower (73 of 100 correct, AUC 0.82).
- **For new patients I expect** about 74 of 100 correct and an AUC of about 0.825.

## Please know this before using it

1. **A percentage is about a group, not a promise.** "30%" means that of 100 similar patients, about 30 were alive. It cannot say which 30.
2. **Do not use it alone to stop, limit or refuse treatment.** Discuss it with the treating doctor. Past care decisions are part of the numbers, so a low percentage could otherwise make itself come true.
3. **Only for patients still in hospital on day 3.** Nobody in your list died or left earlier, so it knows nothing about those patients.
4. **I left out some columns on purpose.** Where the patient went afterwards, the bill, highest lactate, nursing hours, last physiotherapy score, days on antibiotics, ward changes and the dates of leaving or death are only complete later. Using them would make the test look better (AUC about 0.89) but would not help on day 3. I also left out the dietitian score, because the list does not say when it was taken. It made almost no difference.
5. **Palliative care and feeding tube count only if they happened by day 3.** Please fill in the date with every "yes". "No" should mean "not so far". If you do not know, leave it empty.
6. **Please have someone check the kidney column.** Patients admitted for kidney failure have the same average kidney value (about 70) as everyone else. That is strange, and this column matters a lot to the result.
7. **Empty cells are fine**, but the more that are empty, the rougher the answer. A row with nothing filled in simply gets about 50%.
8. **It learned from one list, with arrivals from January 2021 to January 2024.** Before using it in another hospital, or for real decisions, check it on recent patients there.

## How to use it

Ask someone comfortable with a computer to do this once with you:

1. Put the new patients in a spreadsheet with the same column names as `patients.csv`, and save it in this folder as `new_patients.csv`.
2. Run `python3 predict.py new_patients.csv out.csv`
3. Open `out.csv`. It has one number per patient, in the same order. 0.72 means 72%.

Keep `predict.py`, `model_lib.py` and `model.json` together, as all three are needed. `train.py` is only for rebuilding the calculator from `patients.csv`.

*For a technical reader: logistic regression on day 1-3 data, with gaps filled from each patient's other values. More complex methods (boosted trees, curves, interactions) were no better.*
