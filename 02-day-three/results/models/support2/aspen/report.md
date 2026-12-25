# Chance of being alive after six months

## In short

You give the tool a list of patients and it gives back a percentage for each one: the chance that this person is alive after six months (182 days). **At a yes/no level it is right about 72 times out of 100.** That is clearly better than guessing (about 52 out of 100), but it is still wrong for more than 1 patient in 4. Use it as background information, never as the only reason for a care decision.

## How good is it?

I tested it on patients it had not seen while learning, rotating through your list so that all 4,905 patients were tested once.

| Question | Result |
|---|---|
| If it must say "alive" or "not alive", how often is it right? | About 72 in 100 |
| Take one patient who lived and one who died. How often does it give the higher chance to the one who lived? | About 80 in 100 (50 would be a coin toss) |

The percentages themselves can mostly be taken at face value:

| The tool said | Really alive after six months |
|---|---|
| under 10% | 8% |
| 20-30% | 29% |
| 40-50% | 45% |
| 60-70% | 62% |
| 80-90% | 84% |
| over 90% | 93% |

So "70%" means: of 100 similar patients, about 70 were alive six months later. It cannot say which 70. Results near 50% mean "we don't really know". Very low results are slightly too gloomy.

It is less good at telling patients apart within heart failure, and within organ failure combined with cancer.

## What matters most

Strongest first. Figures are from your list, where 52 out of 100 patients overall were alive after six months.

1. **How sick the body is overall.** This is a hospital score ("aps") built from things like blood pressure, breathing and blood tests. Lowest scores: 66 in 100 alive. Highest scores: 15 in 100.
2. **An early "do not resuscitate" order** (written by day 3). With one: 22 in 100 alive. Without: 58 in 100. The order does not cause the death; it is mostly written for people who are already very ill.
3. **Managing daily life** (washing, dressing, eating). Little or no help needed: 63 in 100. A lot of help needed: 36 in 100.
4. **Being in a coma.** Fully awake: 60 in 100. Deep coma: 16 in 100.
5. **The main illness.** Heart failure 73 in 100, chronic lung disease (COPD) 66, organ failure with infection 54, liver cirrhosis 53, colon cancer 52, lung cancer 36, organ failure with cancer 26, coma 24.
6. **Cancer that has spread.** 37 in 100, against 59 with no cancer.
7. **Age.** Under 45: 61 in 100. Over 85: 44 in 100. Age matters, but less than many people expect; how ill someone is matters more.
8. **Days already in hospital before joining the list.** One day: 56 in 100. More than ten days: 31 in 100.

Single blood tests, sex and education added very little on top of these. These are patterns, not causes: changing one of them would not necessarily change what happens.

## Please know this before using it

- **It is meant for around the third day** after a patient joins the list, because most measurements in your list are from day 3.
- **Some columns are ignored on purpose.** Your list has information that is only known later: the date and place of death, total days in hospital, the bills, the average amount of treatment, the two-month check-up, and do-not-resuscitate orders written after day 3. Using them would make the test look wonderful, but it would be cheating: you don't have them for a new patient.
- **Race and income are also not used.** The tool worked about equally well for men and women and for the Black, Hispanic and white patients. There were too few Asian and "other" patients to be sure.
- **Empty boxes are fine**, but the more is missing, the less reliable the answer. With a quarter of the boxes empty on average, it was right a little less often in my test. A completely empty patient gets 43%, which means nothing.
- **The patients are from long ago.** The column notes mention December 1994. Care has improved since, so today's patients may do better than the tool says. Someone should check it on recent patients before it is used for real care.
- **It only knows very ill hospital patients** with the illnesses above. Don't use it for anyone else.
- **It is not a medical device or a doctor.** Please talk about any result with the medical team.

## How to use it

Put the new patients in a spreadsheet with the same column headings as `patients.csv`, one row each, and save it as `new_patients.csv` in this folder. Leave anything you don't know empty. Someone comfortable with a computer can then run this one line in the folder:

    python3 predict.py new_patients.csv out.csv

`out.csv` will have one number per patient, in the same order. 0.73 means 73%.

Keep `predict.py`, `model_lib.py` and `model.joblib` together, since the tool needs all three. `train.py` is only for rebuilding it.

## How it works, for the curious

It is an average of four different prediction methods that each learned from your list. I also trained them on copies of the patients with boxes randomly emptied, so that they cope with missing information.
