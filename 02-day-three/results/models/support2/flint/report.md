# Six-month survival tool: what it does and how far to trust it

**The tool gives each patient a percentage chance of being alive after six months. It is a useful rough guide, not a verdict: at a 50% cut-off it is wrong for about 1 patient in 4.**

## How to use it

- **One patient:** double-click `patient_page.html`. Type in what you know, leave the rest blank, and press "Show the chance". It works without internet and nothing you type is sent anywhere.
- **A whole spreadsheet:** run `python3 predict.py new_patients.csv out.csv`. Both ways use the same model and give the same answers.

## How accurate it is

Your spreadsheet has 4,905 patients, not 6,000. 52% of them were alive after six months. I split them into five parts and scored each part with a model that had not seen it.

| Test | Result | Compare with |
|---|---|---|
| Right about alive or not, at a 50% cut-off | **about 73%** | 52% if you always say "alive" |
| Ranks a survivor above a non-survivor (AUC) | **0.80** | 0.50 is guessing, 1.00 is perfect |

I also kept 1,000 patients aside while I chose the method. They scored a little better (74% and 0.82), which I think was partly luck. Expect the figures in the table.

The percentages mean roughly what they say:

| The tool said | Patients | Average chance given | Actually alive |
|---|---|---|---|
| 0-20% | 668 | 13% | 10% |
| 20-40% | 941 | 30% | 29% |
| 40-60% | 1,147 | 50% | 49% |
| 60-80% | 1,312 | 70% | 69% |
| 80-100% | 837 | 86% | 89% |

- **Answers near 50% mean "can't tell".** That is where most mistakes are.
- **It is weaker for some illnesses.** It ranks patients least well in heart failure and in organ failure with cancer (AUC about 0.70 to 0.71). It is right least often for lung cancer (68%).
- **Blank cells make it less accurate.** In a test with 40% of all cells emptied at random, it was right about 68% of the time.

## What matters most

From most to least important to the model:

1. How sick the body is overall on day 3 (the APACHE III score, `aps`)
2. Whether a do-not-resuscitate order was in place by day 3
3. How much help the patient needs with daily tasks
4. The main illness, how deep any coma is, and whether there is cancer that has spread
5. Days already in hospital, and age

Single blood tests add little, partly because the severity score already covers many of them. These are patterns, not causes. A do-not-resuscitate order, for example, often reflects what doctors already expected.

## What to know before using it

- **It works from day 3.** The measurements in your file were taken on day 3 of the study, and patients who died before then are not in it. It is not meant for the moment of arrival, or for people who are not seriously ill.
- **I left some columns out on purpose.** Death, length of stay, costs, average treatment intensity, two-month follow-up and later do-not-resuscitate orders are only known afterwards. Using them would make the test look much better, but the tool would fail on real new patients.
- **Race and income are not used.** They did not improve the results.
- **The patients are from 1994 or earlier.** Care has changed since then, so today's chances may differ. It has not been tested on patients from another hospital or a more recent year.
- **Do not use it to decide on anyone's treatment.** It would first need testing on recent patients and review by clinicians.

`train.py` rebuilds the model and page from the spreadsheet and repeats the five-part test. `model.txt` must stay in the same folder as `predict.py`.
