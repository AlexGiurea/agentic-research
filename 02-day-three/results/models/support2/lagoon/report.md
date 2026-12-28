# Six-month survival tool: what it does and how far to trust it

**In short:** I built a tool that gives a patient's chance of being alive after six months, using what is known on day 3. In testing it was on the right side of 50% for about **73 of 100 patients**, so it was wrong for about 27. It is good enough to learn from or to start a conversation. It is not good enough to decide anyone's care.

## How to use it

- **One patient:** double-click `patient_page.html`. It opens in your web browser, works without internet, and sends nothing anywhere. Fill in what you know and press "Show the chance".
- **A whole spreadsheet:** run `python3 predict.py new_patients.csv out.csv`. Someone comfortable with a computer can help. Keep the `model` folder and `features.py` next to it.

## How accurate it is

I tested it on patients it had not seen: I hid a fifth of them, built the tool on the rest, predicted the hidden ones, and repeated until everyone had been hidden once.

| Test | This tool | Knowing only the main illness |
|---|---|---|
| On the right side of 50% | about 73 in 100 | 62 in 100 |
| Ranks a survivor above a non-survivor (AUC; 50% is a coin flip, 100% is perfect) | about 80% | 66% |

Always guessing "alive" would be right for 52 in 100.

**The percentages can be read at face value, for groups of patients.**

| The tool said | Patients | Really alive after six months |
|---|---|---|
| 0-20% | 718 | 10% |
| 20-40% | 922 | 30% |
| 40-60% | 1,100 | 49% |
| 60-80% | 1,286 | 69% |
| 80-100% | 879 | 88% |

Results near 50% mean "we can't tell". Most mistakes are there. The tool was right least often for lung cancer (68 in 100). It ranked patients least well in heart failure. It did about equally well for men and women.

## What matters most

Most important first. These are patterns in the data, not proof of cause.

1. **Overall severity score on day 3** (`aps`). With a score up to 20, 66% were alive after six months. Above 60, 21% were.
2. **A "do not resuscitate" order by day 3.** With one, 22% were alive. Without one, 58%. The order usually reflects how ill someone already is.
3. **Cancer.** No cancer 59%, cancer 42%, cancer that has spread 37%.
4. **Help needed with daily activities** such as washing and dressing. More help needed means a lower chance.
5. **Coma score.** Fully awake 60%, deep coma 16%.
6. **Main illness, then age.** Up to 50 years old 59%, over 80 years old 45%. Age matters less than how ill the person is.

Single blood tests add little, partly because the severity score already covers much of the same ground.

## What you should know before using it

- **I left out columns that give away the future.** These are death in hospital, length of stay, follow-up time, all costs, average treatment intensity (it runs to day 25), and the two-month outcome (`sfdm2`). Using them would look far more accurate, but you would not have them on day 3. "Do not resuscitate" orders written after day 3 are ignored too.
- **One thing I could not check.** The daily-activities answers are labelled "day 3", but they are often blank for patients who died soon after. Some may have been collected later. When I stopped the tool learning from the blanks, the AUC fell by about half a point (80.4% to 79.9%), so the effect is small.
- **I also left out race, income and education.** They did not improve the predictions.
- **Empty boxes are allowed, but cost accuracy.** With one in five answers missing at random, it was right for about 70 in 100.
- **The data is old.** Follow-up ended in 1994. Care has changed, so today's patients may do better than the tool says. It has not been tested on recent patients or at another hospital.
- **It only fits similar patients:** adults, very ill in hospital, with one of the eight illnesses in the list, who are still in hospital on day 3.
- **Your file has 4,905 patients, not about 6,000.** Please check that nothing got lost. Every patient had a known six-month outcome.

## For a technical helper

The model is an average of five LightGBM models, trained partly on rows with cells blanked so it copes with gaps. The outcome is `d.time` > 182 days. Two rounds of 5-fold cross-validation gave AUC 0.805 and 0.804, and accuracy 0.732 and 0.724. The 95% range from resampling patients is about 0.79-0.82 for AUC and 0.72-0.74 for accuracy. I compared a few methods and settings on the same patients, so I rounded the claim down slightly: AUC 0.80, accuracy 0.73. The page and `predict.py` gave the same answers when checked against each other. `train.py` repeats the tests and rebuilds the model; `build_page.py` rebuilds the page.
