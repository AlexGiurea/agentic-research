# Chance of being alive after six months

## The short answer

I built a tool that reads a patient's details and gives a percentage: the chance that they are alive six months (182 days) later. It learned from your list of 4,905 patients, of whom 52% were alive at six months.

**It is useful, but it is often wrong about individual people.** Using a 50% cut-off, it is right about **72 times out of 100**. Saying "alive" for everybody would be right 52 times out of 100. Use it as background information. It should not decide anyone's care.

## How good is it?

I tested it only on patients it had not seen while learning. I hid a tenth of the list, trained on the rest, checked the hidden part, and repeated until every patient had been hidden once.

- **Right or wrong at 50%:** 72% right.
- **Putting patients in order:** take one patient who lived and one who died. The tool gives the higher chance to the one who lived about 80 times out of 100 (AUC 0.80; a coin toss is 50).
- **Are the percentages honest?** Mostly yes, as this table shows.

| Tool said about | Patients | Really alive at six months |
|---|---|---|
| 5% | 399 | 7% |
| 25% | 372 | 25% |
| 45% | 532 | 44% |
| 55% | 545 | 51% |
| 75% | 702 | 75% |
| 92% | 164 | 93% |

A result of 75% means: of 100 patients like this, about 75 were alive after six months and 25 were not. Results between 40% and 60% mean "it could go either way".

It is weaker for some illnesses. It was right about 67% of the time for lung cancer and 69% for colon cancer. For cirrhosis (liver disease) its percentages were about 5 points too hopeful.

## What matters most

Most important first. These are patterns in your list. They do not prove that one thing causes another.

1. **The illness, and whether cancer has spread.** This matters most. Alive at six months: heart failure 73%, the lung disease COPD 66%, organ failure with severe infection 54%, cirrhosis 53%, colon cancer 52%, lung cancer 36%, organ failure with cancer 26%, coma 24%.
2. **How sick the body is overall.** This is the "aps" score, made from things like blood pressure, breathing and blood tests. In the fifth of patients with the lowest scores 66% were alive, and in the fifth with the highest scores 25%.
3. **A "do not resuscitate" order (DNR).** With no order 58% were alive; with an order, 21% to 25%. The order is mostly a sign that doctors or family already expected the worst. It does not mean that the order causes death.
4. **Daily activities.** This means needing help with things like washing and dressing. 61% of those needing no help were alive, and 36% of those needing the most help.
5. **How deep a coma is.** With no coma 60% were alive; in the deepest comas 16%.
6. **Age.** It matters, but less than many people expect: 61% alive up to age 45, and 46% between 75 and 85. Illness matters much more.

Days already spent in hospital also help a little. Most single blood tests add little, because the overall sickness score already covers them. Sex and race made almost no difference.

## Before you use it

- **The patients are from long ago.** The notes with your list mention follow-up up to 1994. Care has changed since then, so today's chances may be different, and I could not check this. Someone should test it on recent patients before relying on it.
- **It is for similar patients only:** very ill adults in hospital with one of the eight illnesses above. It is not for healthy people, children or other illnesses.
- **It needs details from about the third day in hospital.** It cannot be used properly on arrival.
- **Blank cells are fine**, but more blanks mean a rougher answer. When I blanked one cell in ten, the 80 out of 100 above became 79. The illness, "aps" score, DNR, coma and daily activities are the most important to fill in.
- **It gives a percentage and no reasons.** Please talk to a doctor about any real patient.
- The tool ignores the "death" and "d.time" columns. They say what happened later, so using them would be cheating.

## How to use it

1. Make a copy of `patients.csv`, keep the top row of column names, and replace the patients with your new ones, one per row. Leave unknown cells empty. Save it as `new_patients.csv` in this folder.
2. Open a command window in this folder and run: `python3 predict.py new_patients.csv out.csv`. If this is new to you, someone comfortable with computers can do it in a minute. The computer needs Python with pandas, scikit-learn and xgboost.
3. Open `out.csv`. It has one number per patient, in the same order. 0.63 means 63%.

Keep `model.pkl`, `survival_features.py` and `survival_model.py` in the same folder; the tool needs them.

## For a technical reader

The model averages four methods: a logistic regression with curves, a support vector machine, boosted trees, and a boosted survival model. Results come from 10-fold cross-validation: AUC 0.804 (95% range 0.791 to 0.815), accuracy 0.724 (0.712 to 0.735), Brier score 0.180. I chose the methods using the same patients, so I state slightly rounded-down figures in `claim.json`. Nobody was lost to follow-up before 182 days. `train.py` rebuilds everything.
