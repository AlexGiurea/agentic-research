# How likely is a patient to be alive in six months?

## Can you trust it?
**Partly. Use it as a rough guide for groups of patients, not to decide anything about one person's care.**

- On patients it had not seen, it was right about **73 times out of 100** when asked "alive in six months, yes or no?". Always guessing "alive" would be right 52 times out of 100.
- Given one patient who lived and one who died, it gives the higher chance to the right one about **80 times out of 100** (an AUC of 0.80; a coin toss is 0.50).
- Its percentages are honest on average. The people it gave about 25% were alive 23% of the time, those given about 65% were alive 69% of the time, and those given about 85% were alive 89% of the time.
- It is often unsure. For about 3 in 10 patients it is fairly certain (at least 80% either way), and it is right on 90% of them. For about 1 in 4 it says 40-60%, and there it is barely better than a guess (56% right).

I tested it by repeatedly hiding a tenth of your patients, building the tool from the rest, and checking it on the hidden ones. Expect similar results only on new patients like those in your file.

## What I built
A small program that reads a spreadsheet laid out like yours and writes one number per patient, in the same order: the chance of being alive after 182 days. 0.70 means that about 70 in 100 similar patients would be alive.

To use it, open a terminal in this folder and run:

    python3 predict.py new_patients.csv out.csv

Keep `predict.py`, `train.py`, `features.py` and `model.joblib` together. The program averages three standard prediction methods, which learned from your 4,905 patients.

## What matters most
In order of how much the tool relies on them. These are patterns, not proof of cause.

| What | Alive at six months in your file |
|---|---|
| Overall severity score on day 3 (`aps`) | 65% in the mildest quarter, 28% in the most severe |
| Cancer | 59% with none, 37% if it has spread |
| Coma score | 60% with no coma signs, 27% with high scores |
| "Do not resuscitate" order in place by day 3 | 22% with one, 58% without |
| Main illness | 73% for heart failure (CHF), 24% for coma |

Needing help with daily tasks, a long hospital stay before entering the study, and older age also lower the chance. Age matters less than you might expect once the illness is known.

## Only what is known by day 3
Some columns give the answer away or are only known later, so the tool ignores them: death, death in hospital, length of stay, days of follow-up, all costs, average treatment intensity (it covers days 3-25) and the two-month status. A tool that used them would look far more accurate but would be useless on day 3.

- **Do-not-resuscitate orders** count only if made by day 3. I took `dnrday` 3 to mean day 3 itself; the file does not spell this out. Stopping at day 2 made almost no difference (AUC about 0.003 lower).
- An order marked "after sadm" with no day filled in is treated as not yet made.
- I also left out race, income, education and the estimated daily-living score (`adlsc`), because they did not improve the results.

## Before you use it
- **Old data.** Follow-up in the file ends in 1994. Care has changed, so today's patients may do better or worse than it says. It needs checking on recent patients before any real use.
- **Very sick patients only.** It learned from eight serious conditions. It does not apply to other people.
- **Blank cells are allowed**, and are filled with a typical value. More blanks mean a worse answer: with an extra 15% of cells blank, the 80 in 100 above fell to 77. A nearly empty row still gets a number (about 0.69), but it means nothing.
- **It is weaker for some illnesses**, mainly heart failure and organ failure with cancer (about 70 in 100 instead of 80).
- **Do-not-resuscitate orders partly reflect choices** by patients and doctors. A low number must not become a reason to give less care.
