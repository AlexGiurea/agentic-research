# Chance of being alive after six months

## What I built
A program that reads a list of new patients and gives each one a percentage: the chance of being alive six months (182 days) later. It learned from your 4,905 patients. It combines three different methods and averages their answers, which did a little better in testing than the single methods I tried.

To use it, someone has to put the new patients in a spreadsheet with the same column headings as yours, save it as `new_patients.csv`, and type this in this folder:

    python3 predict.py new_patients.csv out.csv

The answers appear in `out.csv`, in the same order as the patients. 0.80 means "80% chance of being alive". There is no screen for typing in one patient.

## How good is it?
I tested it on patients it had not learned from.

- If you split the answer at 50% (alive or not), it is right about **73 times in 100**. Always guessing "alive" would be right 52 times in 100.
- Take one patient who lived and one who died: it gives the survivor the higher percentage about **80 times in 100**.
- The percentages match reality well for complete records:

| It said about | Share actually alive |
|---|---|
| 13% | 11% |
| 31% | 29% |
| 50% | 50% |
| 70% | 72% |
| 85% | 90% |

So it is useful, but it is wrong about one patient in four. A "70%" means that of 10 similar patients, about 7 lived and 3 did not.

## What matters most
In order, judged by how much worse the program gets when that information is scrambled:

1. **How sick the body is overall.** A hospital score (column `aps`) built from measurements such as blood pressure and blood tests. Low scores: 65 in 100 alive. Very high scores: 21 in 100.
2. **Cancer.** No cancer: 59 in 100 alive. Cancer: 42. Cancer that has spread: 37.
3. **Managing daily life** (washing, dressing and so on). Those needing little or no help: 63 in 100 alive. Those needing the most: 36.
4. **Coma.** Not in a coma (score 0): 60 in 100 alive. Deep coma scores: 24.
5. **Type of illness.** Heart failure 73 in 100 alive, chronic lung disease 66, coma 24, organ failure with cancer 26, lung cancer 36.
6. **Age.** It matters, but less than you might expect here: 59 in 100 alive at 50 or younger, 44 in 100 over 85. All these patients were already very ill.

Other blood tests and time already spent in hospital add a little. Sex, race, income and schooling add almost nothing.

These are patterns, not proof of cause. Some items overlap, so the order is a guide.

## Before you use it
- **Fill in as much as you can.** It accepts empty cells, but gets worse. With only age, sex, type of illness and cancer filled in, it ranked the survivor higher only 65 times in 100 and was often too hopeful (on average it said 60% where 52% lived). **Do not trust a percentage from such a thin record.**
- **It is for a patient at about day 3 of the hospital study,** because it uses measurements taken then.
- **I left out some columns on purpose:** death in hospital, days followed, length of stay, bills, the 2-month follow-up, care intensity over later days and "do not resuscitate" orders. Most are only known later, so using them would make the test look far better than real life.
- **The data is old and from one study** (follow-up ended in 1994, according to the column notes). Medicine has changed. I could not test it on patients from another hospital or time.
- **It should not decide anyone's care.** It cannot see what a doctor sees at the bedside. Please talk with the medical team about any individual patient.

*For a technical helper: `train.py` rebuilds the saved model, `check.py` reruns the test and the ranking of what matters, and `model.py` holds the method. I compared several methods using the same patients, so the scores above may be very slightly optimistic.*
