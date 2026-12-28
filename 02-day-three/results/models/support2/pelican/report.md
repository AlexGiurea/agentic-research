# Six-month survival estimate: what I built and whether you can trust it

**Short answer:** it is useful as a rough guide, and its percentages mean what they say. But it is wrong for roughly 1 patient in 4. Please don't use it on its own to make decisions about anyone's care.

## What I built

A small program that reads a list of patients and gives each one a percentage chance of being alive after six months (182 days). It learned from the 4,905 patients in your file. 52% of them lived past six months.

To use it, put new patients in a spreadsheet laid out like yours, saved as CSV, and run:

    python3 predict.py new_patients.csv out.csv

The percentages appear in `out.csv`, as numbers from 0 to 1 (0.70 means 70%), in the same order as your patients. Empty cells are fine, but the more you fill in, the better it does.

## How good is it?

I tested it only on patients it had not seen while learning.

- **Right or wrong at a 50% cut-off:** right for about **72 to 73 in 100** patients. Always guessing "alive" would be right for 52 in 100.
- **Putting patients in order:** take one patient who lived and one who died. It gives the higher chance to the one who lived about **80 times in 100**. A coin toss would manage 50. (This is called AUC.)
- **Are the percentages honest?** Yes, on average:

| The tool said | Patients | Actually alive at six months |
|---|---|---|
| under 20% | 732 | 11% |
| 20 to 40% | 922 | 31% |
| 40 to 60% | 1,102 | 49% |
| 60 to 80% | 1,300 | 70% |
| over 80% | 849 | 88% |

When it is confident (under 20% or over 80%, about a third of patients), it is right about 89 times in 100. Between 40% and 60%, it is really saying "I can't tell".

It is weaker at telling patients apart within some illnesses, mainly heart failure (CHF) and organ failure with cancer (about 71 in 100 on the ordering test, instead of 80).

## What matters most

From most to least important:

1. **The main illness, and whether there is cancer.** Coma, lung cancer, and organ failure with cancer had the lowest survival (24 to 36%). Heart failure had the highest (73%).
2. **How sick the body is overall** (the `aps` score). In the sickest quarter, 28% lived six months. In the least sick quarter, 65% did.
3. **A "do not resuscitate" order.** About 22% of patients with one lived six months, against 58% without.
4. **Daily abilities**, such as washing and dressing without help.
5. **Depth of coma**, then **age**. Age matters less than you might expect: 60% survival in the youngest quarter, 46% in the oldest.

These are patterns, not causes. A do-not-resuscitate order, for example, often reflects that doctors already expected a poor outcome.

## Before you use it

- **The patients are from long ago.** The file's follow-up ends in 1994. Treatment has changed, so the percentages may be off for patients today. It needs checking on recent patients before any real use.
- **It only fits similar patients:** seriously ill, in hospital, with one of the eight illnesses in your file. It means nothing for healthy people or other illnesses.
- **It needs information from about the third day in hospital.** It is not meant for the day of arrival.
- **Blanks matter.** With 1 in 10 cells emptied at random, ordering dropped only slightly (by about 1 in 100). With 3 in 10 emptied, it fell to about 76. Also, a blank for the patient's own answers about daily abilities (`adlp`) tends to lower the estimate, because in your file those were often the sicker patients. A completely blank row still gets a number, but that number means nothing.
- **It is about groups, not fate.** "30%" means about 30 in 100 similar patients lived. It can't say which ones.

## Choices I made for you

- The tool ignores the two columns that give away the answer (`death` and `d.time`), even if they are filled in.
- I left out race and income. They did not make it noticeably better, and it seemed wrong to let them change someone's estimate.
- I treated a heart rate, breathing rate or blood pressure of zero as a missing reading.
- The method is a blend of two standard ones: many small decision trees, and a simpler weighted score.

Keep `predict.py`, `model.pkl` and `model_lib.py` together, because the tool needs all three. `train.py` and `fitlib.py` are only for rebuilding it.
