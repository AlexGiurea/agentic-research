# The chance of being alive after six months

## The short version

I built a tool that gives a percentage for each new patient. I tested it on patients it had not seen:

- **It gets about 72 out of 100 patients right** when "50% or more" is read as "will be alive". Always guessing "alive" would get 52 right.
- **It ranks patients fairly well.** Take one patient who lived and one who died: it gives the higher percentage to the one who lived about 80 times out of 100.
- **The percentages mean what they say, for groups.** Of the patients given 80% or more, 89% were alive after six months. Of those given 20% or less, 10% were.

It is a useful estimate, but it is wrong for more than 1 patient in 4. **It should not decide anyone's care.** Please use it only alongside a doctor.

## What matters most

Strongest first:

| What | In easy words | In your list |
|---|---|---|
| **How sick the body is overall** (`aps`) | A hospital score made from things like blood pressure and blood tests. Higher is worse. | Score up to 20: 66% alive. Score above 60: 21% alive. |
| **The illness, and whether there is cancer** (`dzgroup`, `ca`) | About as important as the score above. | Heart failure 73% alive, lung disease (COPD) 66%, lung cancer 36%, organ failure with cancer 26%, coma 24%. |
| **A "do not resuscitate" order by day 3** (`dnr`, `dnrday`) | The order does not cause death. It is usually written for people who are already very ill. | With one: 22% alive. Without: 58%. |
| **How deep a coma is** (`scoma`) | 0 means no coma. Higher is worse. | Score 0: 60% alive. Above 60: 14%. |
| **Help needed with daily life** (`adls`, `adlp`) | Washing, dressing, eating and so on. | No help needed: 63% alive. Help with 6 or 7 things: about 36%. |
| **Age** | It matters, but less than many people expect. | 50 or younger: 59% alive. Over 80: 45%. |
| **Days in hospital before joining the study** (`hday`) | A longer stay is a worse sign. | First day: 56% alive. More than a week: 34%. |

Age is a smaller factor than illness. If every patient in the list were 80 instead of 50, with all else the same, the average chance would fall only from 55% to 48%. The other blood tests and measurements each add very little.

These are patterns in the list. They do not prove that one thing causes another.

## How to use it

Someone comfortable with computers may need to help the first time, because the computer needs Python.

1. Make a copy of `patients.csv` and name it `new_patients.csv`. Keep the top row with the column names and delete the patients.
2. Type in each new patient, one per row. Use the same words as in the original list, for example `CHF` or `metastatic`. Leave a cell empty if you don't know it.
3. In this folder, run: `python3 predict.py new_patients.csv out.csv`
4. Open `out.csv`. The first number belongs to the first patient, and so on. `0.73` means a 73% chance.

Keep all the files in this folder together.

## Before you rely on it

- **Fill in the important cells.** With about a third of the cells empty, it gets about 69 out of 100 right. With only age and illness, about 63. A completely empty row gets 52%, which is just the average.
- **It uses what is known by day 3 in hospital.** I left out columns that are only known later: hospital costs, length of stay, average treatment intensity, the two-month check-up, and whether the patient died. They would make the test look much better, but you would not have them for a new patient. Later "do not resuscitate" orders are ignored for the same reason.
- **I also left out race and income.** They did not clearly improve the result.
- **The list is old.** Its notes mention deaths up to the end of 1994. Care has changed since then, so today's patients may do better than the tool says. It should be checked on recent patients before any real use.
- **It only suits patients like those in the list**: very ill adults in hospital with one of its eight illness groups.
- **It is weaker for some illnesses**, mainly heart failure and organ failure with cancer.

## How I tested it

There were 4,905 patients, and 52% were alive after 182 days. I split them into five parts. Each part was predicted by a tool that had learned only from the other four. That gave a ranking score (AUC) of 0.80 and 72% correct.

One result was lower, and you should know about it. The first group of 981 patients I set aside scored 0.76, with 69% correct. I looked for a fault and found none. Ten other random splits gave 0.77 to 0.82, with an average of 0.80, so that group seems to have been harder by chance. For a new group of around 1,000 patients, expect something between 0.76 and 0.82.

The final tool averages three kinds of prediction method and learned from all 4,905 patients. A backup version helps when important cells are empty. My honest expectation for new patients is in `claim.json`: 0.797 for ranking and 71.8% correct.
