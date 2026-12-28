# Chance of being alive after six months

## What you have
- **patient.html**: double-click it to open it in your web browser. Type in what you know about a patient and it shows a percentage. It needs no internet and nothing you type leaves your computer.
- **predict.py**: does the same for a whole file of patients (`python3 predict.py new_patients.csv out.csv`). Someone comfortable with computers may need to run this one.

## How good is it?
It is fairly good, but it is often wrong about individual people.

I tested it by hiding one fifth of the 4,905 patients, letting it learn from the rest, then checking its answers on the hidden ones. I repeated this until everyone had been hidden, three times over.

- **Right about 72 times in 100** when you read "over 50%" as "alive". Always guessing "alive" would be right 52 times in 100.
- **Ranking score 0.80** (called AUC). Take one patient who lived and one who died: it gives the survivor the higher percentage about 80 times in 100. A coin toss would be 50.
- **The percentages mean what they say**, on average:

| It said about | Patients | Actually alive after six months |
|---|---|---|
| under 10% | 300 | 5 in 100 |
| 20-30% | 425 | 22 in 100 |
| 40-50% | 531 | 44 in 100 |
| 60-70% | 644 | 66 in 100 |
| 80-90% | 711 | 87 in 100 |

- About one patient in three gets a clear answer (80% or more, or 20% or less). Those were right about 88 times in 100. About one in four lands between 40% and 60%, which is close to "we cannot tell".

On new patients from the same hospitals and years I expect about the same: 0.80 and 72 in 100.

## What matters most
In order of how much the tool relies on each:

1. **How sick the body is** (the "APS" score, built from measurements such as blood pressure and blood tests). Sicker means a lower chance. This matters most by a clear margin.
2. **Cancer.** In this data about 59 in 100 without cancer were alive at six months, 42 with cancer, and 37 with cancer that had spread.
3. **A "do not resuscitate" order.** About 58 in 100 without one were alive, against about 21 to 25 with one. This does **not** mean the order causes death: it is usually written because doctors and families already see that the patient is very ill.
4. **Needing help with daily activities** such as washing or dressing. More help means a lower chance.
5. **The main illness.** Coma was worst (24 in 100 alive), then multiple organ failure with cancer (26) and lung cancer (36). Heart failure was best (73).
6. **Depth of coma.** A deeper coma means a lower chance.
7. **Age.** Older means a lower chance, but it matters less than you might expect here, because everyone in the data was already very ill.

Sex, schooling and income made very little difference. These items overlap (for example, cancer and main illness), so read the order as a guide. It shows what goes along with survival, not what causes it.

## Before you use it
- **It is not medical advice.** Please do not use it to decide about anyone's treatment. Speak with the medical team.
- **The data is old.** Follow-up ended in 1994. Treatment has changed, so today's chances may well be different. I could not test this.
- **It only fits patients like these:** adults, very ill, in hospital, assessed around their third day. It is not for children or healthy people.
- **Fill in as much as you can.** With only the basics (age, sex, illness, cancer, other illnesses) it is much weaker: ranking score 0.67, right 63 times in 100. Several boxes need numbers from a nurse or doctor, especially the APS score.
- **The "do not resuscitate" box reflects doctors' own judgement.** Without it the tool is only slightly weaker (0.79).
- **Race is not used.** The tool worked about equally well for white, Black and Hispanic patients. There were too few patients in other groups to judge.
- The two columns that record what happened (death and days of follow-up) are never used to make a guess.

## For a technical reader
The estimate is the average of a logistic regression and a gradient-boosted tree model (LightGBM). Training added low-weight copies of patients with cells blanked, so half-filled forms give sensible numbers. Scores are from 3 repeats of 5-fold cross-validation (accuracy 0.725, AUC 0.804, Brier 0.180). I chose between model types using the same kind of cross-validation, so these may be very slightly optimistic; the claimed figures are rounded down a little. To rebuild: `python3 train.py` then `python3 make_page.py`.
