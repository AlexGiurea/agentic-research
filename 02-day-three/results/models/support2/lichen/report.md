# Chance of being alive after six months

## What you have

A tool that reads a list of new patients and gives each one a chance of being alive six months (182 days) later. It learned from the 4,905 patients in your spreadsheet. It combines four different prediction methods and averages their answers.

**How to run it** (you, or someone who can open a command window): put the new patients in a file laid out like `patients.csv`, then run

    python3 predict.py new_patients.csv out.csv

`out.csv` has one number per patient, in the same order. Multiply by 100 for a percentage: 0.72 means 72%. There is no screen to type a patient into.

## How good is it?

I tested it on patients it had not learned from, taking turns so that every patient was tested once.

- **Right about 73 times in 100** when "over 50%" is read as "will be alive". Always guessing "alive" would be right 52 times in 100.
- **Ranking: about 80 in 100.** Take one patient who survived and one who did not. The tool gives the survivor the higher chance about 80 times in 100.
- **The percentages are mostly close to what happened.** Of the patients given about 75%, about 75% were alive. At the two ends it is a little too cautious (not far enough from 50%): those given about 15% survived 11% of the time, and those given about 85% survived 89%.
- **When it is confident (80% or more, or 20% or less) it was right about 90 times in 100.** That covers only about 3 patients in 10. For the rest, the honest answer is "it could go either way".

On new patients from the same hospitals and years, I expect about the same or very slightly worse.

## What matters most

In order of how much the tool relies on each:

1. **How ill the body is on day 3**: the overall sickness score, pulse, blood pressure, breathing and temperature. This matters most by far.
2. **Cancer**, especially cancer that has spread. Alive at six months: no cancer 59%, cancer 42%, spread cancer 37%.
3. **A "do not resuscitate" order in place by day 3.** This mostly reflects that doctors and families already saw the patient was very ill. It does not show that the order causes death.
4. **Needing help with daily tasks** such as washing or dressing.
5. **How deep a coma is**, if there is one.
6. **The main illness.** Alive at six months: heart failure 73%, lung disease (COPD) 66%, organ failure with severe infection 54%, liver cirrhosis 53%, colon cancer 52%, lung cancer 36%, organ failure with cancer 26%, coma 24%.
7. **Age.** It matters less than you might expect in this very ill group. Alive at six months: up to 50 years 59%, 51 to 65 53%, 66 to 80 49%, over 80 45%.
8. **Blood, urine and oxygen tests**, and **how long the patient had been in hospital**, add a little.

Sex, years of schooling and the count of other illnesses added almost nothing. These items overlap (a cancer diagnosis says something about both "cancer" and "main illness"), so treat the order as a guide, not an exact ranking.

## What I deliberately left out

- **Things only known later**, such as length of stay, hospital costs, death in hospital and the two-month follow-up. Using them would make the test results look better, but you would not have them for a new patient, so the tool would mislead you.
- **Race and income.** Leaving them out made no difference to accuracy.

## Before you use it

- **It is not a medical decision maker.** It should not be used by itself to decide on treatment, or on whether to resuscitate someone. A doctor who knows the patient should make those calls.
- **The data is old.** The follow-up ended in 1994. Treatment has changed, so today's patients may do better or worse than it says.
- **It only fits patients like these**: adults who were seriously ill in hospital with the illnesses listed above.
- **It expects information from about day 3** of the stay, not the moment of arrival.
- **Fill in as much as you can.** It still answers when cells are empty, but the number is less reliable. A completely empty row gets about 17%, which means nothing. I did not measure how much accuracy drops as cells are removed.
- **It has not been tested on another hospital's patients.** Before relying on it, check it against some recent patients whose outcome you already know.

## Files

`predict.py` (run this), `common.py` and `model.joblib` (needed by it), `train.py` (how it was built and tested), `claim.json` (expected scores).
