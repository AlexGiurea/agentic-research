# Chance of being alive after six months

**You now have a tool that gives each new patient a percentage for being alive six months (182 days) after arrival. It is right about 3 times out of 4. It can support a conversation, but it should never decide a patient's care by itself.**

## What I built

The tool learned from your 6,000 patients. About half of them (3,016) were alive after six months. It uses what is known by day 3 of the stay: age, main illness, blood tests, pulse, breathing and so on. It does not use the date of death or the last-news date.

To use it, someone puts new patients in a spreadsheet with the same columns as yours and runs this in this folder:

`python3 predict.py new_patients.csv out.csv`

The new file, `out.csv`, has one number per patient, in the same order. For example, 0.70 means a 70% chance. Empty cells are fine: the tool fills in a likely value from the patient's other information. The more cells are empty, the less sure the answer.

## How good it is

I tested it many times on patients it had not seen while learning.

- **Right or wrong:** if 50% or more counts as "will be alive", it is right for about **75 in 100** patients. Always guessing the same answer is right for about 50 in 100. Using age alone is right for about 64 in 100.
- **Ranking:** take one patient who lived and one who died. The tool gives the higher chance to the one who lived about **83 times in 100**. (Experts call this an AUC of 0.83.)
- **The percentages can be taken at face value for groups:**

| The tool said about | Really alive after six months |
|---|---|
| 5% | 4% |
| 25% | 26% |
| 45% | 45% |
| 75% | 74% |
| 94% | 94% |

It worked about equally well for women and men. It also held up when it learned from earlier patients and was tested on those who came from July 2023 on (right for 74 in 100).

## What matters most

The most important things come first. The percentages show how many patients in your list were alive after six months.

1. **Age.** Under 60: 73%. Age 60 to 69: 57%. Age 70 to 79: 45%. Age 80 and over: 29%.
2. **Kidney blood test (eGFR, higher is better).** Below 30: 10%. 30 to 59: 27%. 60 to 89: 54%. 90 or more: 80%. Please see the first warning below.
3. **Main illness.** Advanced cancer was lowest (32%), then liver failure (43%). The others were between 52% and 59%, with major bleeding the highest.
4. **A feeding tube, or a visit from the palliative care team, by day 3.** About 24% were alive in each group, against about 53% of the others.
5. **Signs of being very unwell on day 3.** Fast breathing, fast pulse, confusion, low albumin (a blood protein) and high lactate (a sign of body stress) all lower the chance.

Sex, weight and number of medicines made almost no difference once the rest was known. People from care homes did much worse (25% alive), but mostly because they were older and frailer.

**These are signs, not causes.** A feeding tube or a palliative care visit does not shorten life in this list. Those patients were probably already sicker. Please never hold back such care to "improve" the number.

## What to know before using it

- **Please have someone check the kidney column.** Patients who came in with kidney failure have the same average kidney result (70) as everyone else. That is odd, as it should be much lower. The column also moves closely with age and general sickness. Ask where the numbers come from and whether they are really from day 3. If the column turned out to be wrong, the tool could be rebuilt without it and would be almost as good (right for 74 in 100).
- **Only for patients still alive on day 3.** Nobody in your list died before then. The tool does not work on the day of arrival, and it would look too hopeful for a patient who may not reach day 3.
- **Fill in only what was known by day 3.** A feeding tube or palliative visit that came later should not be entered as "yes". The dietitian score has no date in your file, so please check that it is also from the first three days.
- **About 1 in 4 answers is wrong,** mostly when the chance is near the middle. Between 35% and 65%, read it as "could go either way".
- **It describes groups, not one person's fate.** 20% means about 20 in 100 similar patients were alive. It does not know the patient's wishes, new treatments or anything outside the spreadsheet.
- **Some dates look wrong.** 85 patients have a last-news date that is still in the future (after 25 December 2026). They may have been shifted for privacy or typed wrongly. I kept these patients, but please ask whoever made the list, because the results depend on those dates.
- **Another hospital may be different.** Before real use, a doctor should compare the tool with what happens to your own new patients, and repeat that check every year.

*Files: `predict.py` is the tool and needs `model.json` next to it. `train.py` rebuilds it. `claim.json` holds the expected scores.*
