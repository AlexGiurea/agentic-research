# How likely is a patient to be alive in six months?

## The short answer
I built a tool that gives each patient a percentage chance of being alive after six months (182 days). **You can trust it as a rough guide for groups of patients. Don't trust it as a verdict on any one person.** It gets about 73 out of 100 patients right, so about 27 are wrong.

## How good is it?
I tested it by hiding part of your 4,905 patients, building the tool on the rest, and comparing its answers with what really happened. I repeated this until every patient had been hidden.

| Question | Result |
|---|---|
| How often is it right, if 50% or more counts as "will be alive"? | About 73% (always guessing "alive" gets 52%) |
| Given one patient who lived and one who died, how often does it give the survivor the higher chance? | About 80-81% (a coin flip gets 50%) |

The percentages themselves match reality well:

| The tool said | How many patients | Really alive at six months |
|---|---|---|
| 0-20% | 669 | 9% |
| 20-40% | 930 | 29% |
| 40-60% | 1,221 | 49% |
| 60-80% | 1,326 | 71% |
| 80-100% | 759 | 89% |

So an answer near 10% or 90% tells you a lot. An answer between 40% and 60% means "could go either way".

It is right less often for lung cancer (66%), and it is weaker at telling heart failure patients apart. It did about equally well for men and women.

## What matters most
In order of how much the tool relies on them:
1. **The main illness**, and whether there is cancer that has spread. Coma and organ failure with cancer had the worst outlook. Heart failure and chronic lung disease (COPD) had the best.
2. **How sick the body is overall** (the "aps" score, built from vital signs and blood tests).
3. **A "do not resuscitate" order by day 3.** 22% of these patients were alive at six months, against 58% of the others. The order is a sign of how ill someone is. It doesn't mean the order causes death.
4. **How deep any coma is.**
5. **How much help the person needs with daily life**, such as washing and dressing.
6. **Age.** It matters less than you might expect: 59% of those 50 or under were alive, against 46% of those over 75.

These are patterns, not proof that one thing causes another.

## What to know before using it
- **It should not decide anyone's care.** Please don't use it to choose, refuse or stop treatment, or to tell a family what will happen. That is for the patient's doctors.
- **The data is old.** The follow-up in your file ends in 1994. Care has changed since, so today's real chances may be different. It would need checking on recent patients before any real use.
- **It only fits similar patients:** seriously ill adults in hospital with one of the eight illnesses in your file, on about day 3 of the study. Everyone in the file had lived at least three days.
- **I left some columns out on purpose.** Some only become known later, such as length of stay, final bills, average treatment intensity and death in hospital. Using them would make the test score look better, but you wouldn't have them for a new patient. I also left out race, income and education.
- **Blanks are allowed, but they cost accuracy.** When I blanked 30% of the cells at random, it was right about 70% of the time instead of 73%. Blanks also carry some meaning: very ill patients often couldn't answer the questions about daily life ("adlp"), so leaving that empty can lower the answer. If the row is mostly empty, ignore the result.

## How to use it
Put new patients in a spreadsheet with the same columns as `patients.csv`, save it as `new_patients.csv` in this folder, and run:

    python3 predict.py new_patients.csv out.csv

`out.csv` has one number per patient, in the same order. For example, 0.80 means an 80% chance. If this step is unfamiliar, someone comfortable with computers can do it in a minute.

Keep `predict.py`, `features.py`, `model.py` and `model.joblib` together, because the tool needs all four. `train.py` rebuilds the tool from your file. `claim.json` holds the two scores I expect on new patients.
