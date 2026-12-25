# Chance of being alive six months later

## What I built
A tool that reads a list of very ill patients and gives each one a percentage: the chance of being alive six months (182 days) later, using only what is known by day 3. It learned from your 4,905 patients. It averages four different prediction methods, which did slightly better together than any one alone.

## How good it is
I tested it on patients it had not learned from (hiding one fifth at a time).

- **Right or wrong:** if "50% or more" is read as "will be alive", it is right about **72 times in 100**. Calling everyone "alive" would be right 52 times in 100.
- **Ranking:** take one patient who survived and one who did not. It gives the survivor the higher percentage about **80 times in 100** (this is the "AUC" of 0.80; 0.50 is a coin toss).
- **The percentages mean roughly what they say.** Among patients given 70-80%, 75% were alive. At the ends it is a little cautious: among those given under 10%, 4% were alive.
- **It is often unsure.** For patients given below 20% or above 80% (about 28 in 100), it was right about 90 times in 100. For patients given 35-65% (about 37 in 100), it was right only about 57 times in 100, not much better than a coin toss.
- It is not equally good for every illness. It separates patients less well in heart failure and in multiple organ failure with cancer (about 71 in 100) than in sepsis or cirrhosis (about 80).

## What matters most
In order, by how much the tool gets worse when that information is scrambled:

1. **How sick the body is overall** on day 3 (the "aps" severity score). This matters most.
2. **Cancer**, especially if it has spread. Alive at six months: 59 in 100 without cancer, 42 with cancer, 37 with cancer that has spread.
3. **Being able to manage daily activities** (washing, dressing and so on).
4. **Coma or reduced consciousness.**
5. **A "do not resuscitate" order** in place by day 3.
6. **Which illness** the patient has.
7. **Age.** It matters, but less than you might expect: alive at six months were 59 in 100 under age 50 and 45 in 100 over age 80.

Blood tests, days in hospital and vital signs added a little. Sex, education and other long-term illnesses added very little. Several of these overlap (for example, the severity score is partly built from vital signs and blood tests), so a low place does not mean something is medically unimportant. These are patterns, not proof of cause.

## Before you use it
- **Do not use it to decide anyone's care.** It is a statistics exercise on one dataset, not a tested medical device. A doctor knows things it does not.
- **The data is old** (deaths were followed up to the end of 1994). Treatment has changed, so today's patients may do better or worse than it says.
- **It only suits similar patients:** adults seriously ill in hospital with these kinds of illness, still alive on day 3.
- **"Do not resuscitate" can mislead.** It reflects a decision by doctors and families, which may itself affect survival. A low percentage must never be the reason for such an order.
- **Missing information is allowed**, but the more that is blank, the less to trust the number. My test figures are for patients with about as many blanks as in your file.
- **Things I left out on purpose**, because they are not known on day 3: length of stay, costs and charges, death in hospital, the two-month follow-up, average treatment intensity (days 3-25), and later "do not resuscitate" orders. Using them would have made the test scores look better than real life. I counted the first day in the study as day 1. I also left out race and income.

## How to use it
Put new patients in a file with the same column names as your spreadsheet, called `new_patients.csv`, in this folder. You, or someone helping you, type this one line in a terminal opened in this folder:

    python3 predict.py new_patients.csv out.csv

`out.csv` then holds one number per patient, in the same order. It is a fraction: 0.73 means a 73% chance.

(For a technical helper: `train.py` rebuilds `model.joblib`; `features.py` lists the inputs; test figures come from 5-fold cross-validation, repeated twice.)
