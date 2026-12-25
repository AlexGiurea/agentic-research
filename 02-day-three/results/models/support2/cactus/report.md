# The chance of being alive after six months

## The short answer
I built a tool that gives each patient a percentage: the chance of being alive six months (182 days) after joining the study. It uses only what is known by day 3. It learned from the 4,905 patients in your list.

**It is a useful guide, but it is often wrong about one person.** At a 50% cut-off, it is right for about 72 of every 100 patients. Always guessing "alive" would be right for 52 of every 100.

## How good is it?
I tested it on patients it had not seen while learning, by hiding a fifth of the list at a time.

| Question | Result |
|---|---|
| How often is it right at a 50% cut-off? | About 72% |
| If you take one patient who lived and one who died, how often does the one who lived get the higher percentage? | About 80% (a coin toss gives 50%) |
| The same test, using only age and type of illness | About 69% |

The percentages can be taken at face value for groups of patients:

| The tool said about | Really alive after six months |
|---|---|
| 15% | 12% |
| 35% | 36% |
| 55% | 54% |
| 75% | 72% |
| 85% | 88% |

So "75%" means that about 3 in 4 similar patients were alive. It does not say which ones.

## What matters most, in easy words
From most to least important:

1. **How sick the body is on day 3.** This is the hospital's illness score (`aps`). It adds up things like blood pressure, breathing and blood tests. In the sickest quarter of patients, 28% were alive after six months. In the least sick quarter, it was 65%.
2. **The type of illness, and whether there is cancer.** About 73% of heart failure patients were alive, but only 36% with lung cancer and 24% in a coma. When cancer had spread, it was 37%.
3. **How deeply unconscious the person is** (`scoma`). With a high score (above 40), 24% were alive.
4. **A "do not resuscitate" order by day 3.** With one, 22% were alive. Without one, 58%. The order is mostly a sign that the patient is very ill. It does not show that the order causes death.
5. **Age.** It matters, but less than many people expect: 61% of those up to 45 were alive, and 44% of those over 85.
6. **Needing help with daily life**, such as washing and dressing. More help needed means a lower chance.

Days in hospital before joining the study also helped a little, about as much as number 6. Single blood tests, sex and the number of other illnesses added very little once the points above were known.

These are patterns, not causes. Changing one of these things would not necessarily change what happens to the patient.

## What I left out, and why
- **Things not known on day 3:** death, length of stay, days of follow-up, hospital costs, average treatment intensity (it covers days 3 to 25) and the later check-up result (`sfdm2`). Using them would make the test look better than real life.
- **Later "do not resuscitate" orders.** An order counts only if its day (`dnrday`) is 3 or less. **If the patient has an order made after admission, fill in the day.** Without the day, the tool ignores the order.
- **Race, income and education.** They did not make the predictions better.
- **Whether the patient's own daily-life answers are blank.** This would have helped very slightly, but the blanks may partly come from patients dying before they could be asked.

## How to use it
1. Make a copy of your spreadsheet with the same column headings and one new patient per row. Save it as `new_patients.csv` in this folder.
2. Leave blank anything you don't know, including everything that happens after day 3.
3. Someone comfortable with computers can then run this in the folder:
   `python3 predict.py new_patients.csv out.csv`
4. Open `out.csv`. The answers are in the same order as your patients. 0.62 means 62%.

Keep `predict.py`, `features.py`, `model.py` and `model.joblib` together. `train.py` is only needed to rebuild the tool from new data.

## Please know before using it
- **Do not use it alone to decide on care**, or to stop treatment. A doctor who knows the patient should always have the last word.
- **The patients are from long ago.** The notes with your list say deaths were followed up to the end of 1994. Care has changed, so the percentages may be wrong for patients today. It should be checked on recent patients first.
- **It only suits similar patients:** very ill adults in hospital with one of the eight illnesses in your list.
- **It is weaker for some groups.** It is right for about 67% of lung cancer patients. It also separates patients less well in heart failure, and in organ failure with cancer.
- **Blanks make it less sure.** When I blanked an extra 15% of the cells, it was right for about 71%. The illness score, coma score, type of illness and cancer are the most important to fill in. A fully blank row still gets a number (57%), and that number means nothing.
