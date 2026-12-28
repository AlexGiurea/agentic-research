# How likely is a patient to live another six months?

## The short answer
I built a tool that reads a patient's details and gives a percentage chance of being alive in six months.

**Can you trust it? Partly.** It is right about 73 times out of 100. Its percentages are honest on average, but it can't tell you what will happen to one particular person. Use it as background information, never as the reason to give, stop or refuse care.

## How good it is
I tested it on patients it had not seen while learning.

| Test | Result |
|---|---|
| Yes/no guesses that were right (50% cut-off) | about **73 in 100** |
| Same score if you always guessed "alive" | 52 in 100 |
| Picking who lived, given one patient who lived and one who died | right about **80 times in 100** (this is called "AUC 0.80"; a coin flip is 50) |

Two separate checks agreed. Hiding 981 patients until the end gave 73 in 100 and AUC 0.81. Rotating through all 4,905 patients gave 73 in 100 and AUC 0.80. After the first check I removed education and income, because they made no difference; the second check is on the final version.

**The percentages match real life:**

| The tool said | Patients | Actually alive at six months |
|---|---|---|
| 0-20% | 643 | 9% |
| 20-40% | 918 | 28% |
| 40-60% | 1,249 | 49% |
| 60-80% | 1,430 | 72% |
| 80-100% | 665 | 90% |

- **Near 50%** means "we can't tell". About 1 patient in 4 lands between 40% and 60%, and there the yes/no guess is barely better than a coin flip.
- **Below 20% or above 80%** is much more reliable, but still wrong about 1 time in 10.

I tried several well-known methods. They all scored nearly the same, so a cleverer method is unlikely to do much better with this spreadsheet. The tool averages four of them.

## What matters most
Most important first. These are patterns in the file, not proof of cause.

1. **The illness.** Alive at six months: heart failure 73%, lung disease (COPD) 66%, lung cancer 36%, organ failure with cancer 26%, coma 24%. Cancer that has spread lowers the chance.
2. **How sick the body is overall** (the `aps` score). Higher is worse.
3. **A "do not resuscitate" (DNR) order.** About 22% of patients with one were alive, against 58% without.
4. **Everyday abilities**, such as washing and dressing without help (the `adl` columns).
5. **Depth of coma** (`scoma`).
6. **Age.** It matters less than you might expect once the items above are known.

## Before you use it
- **The patients are from long ago.** The file's notes mention December 1994. Care has changed since, so today's percentages could be off. Have it checked on recent patients before any real use.
- **It only fits similar patients:** very ill adults in hospital with one of the eight illnesses in the file. It doesn't fit healthy people, children or other illnesses.
- **It uses day-3 information.** Most measurements were taken on the third day of the study, so it does not describe someone who has just arrived.
- **DNR orders need care.** They partly reflect a decision about treatment. A low percentage must not be used to justify a DNR order, because that would be circular.
- **It is weaker for some illnesses.** It is right about 68-69 times in 100 for lung and colon cancer, and 76 for heart failure and coma.
- **Empty cells are fine, but cost accuracy.** With an extra quarter of the cells blanked at random, it fell to about 70 in 100. A row with nothing filled in just gets about 49%, which means nothing.
- **What I left out.** The `death` and `d.time` columns are the answer itself, so the tool ignores them. It also ignores race, education and income. It does use sex, which had almost no effect.
- A doctor who knows the patient should always have the final word.

## How to run it
Put new patients in a spreadsheet with the same columns, save it as `new_patients.csv` in this folder, and run:

    python3 predict.py new_patients.csv out.csv

`out.csv` lists one number per patient in the same order. For example, 0.72 means a 72% chance of being alive in six months. If this looks unfamiliar, anyone comfortable with computers can do it for you in a minute.

Keep `predict.py`, `model_lib.py` and `model.joblib` together, because the tool needs all three. `train.py` is only for rebuilding it from new data.
