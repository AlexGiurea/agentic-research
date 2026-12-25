# Six-month survival estimate for hospital patients

## What this is
A small tool that gives each patient a percentage: the estimated chance that they are still alive 182 days (about six months) after the measurements in the spreadsheet were taken. It is built only from the spreadsheet in this folder. Nothing from the internet or any other source was used.

To use it on new patients, put them in a spreadsheet with the same column names as `patients.csv`, one patient per row (blank cells are fine), then run:

    python3 predict.py new_patients.csv out.csv

`out.csv` has one column, `p_alive_6m`, with a number between 0 and 1 for each patient, in the same order. A value of 0.80 means about 80 in 100 patients like this one are expected to be alive at six months. It runs in a few seconds on one CPU core.

## How it works, in plain words
- The data has 4,905 very sick hospital patients. About 52% were still alive at six months.
- The "death" and "days of follow-up" columns are the answer, so they are not used as inputs. If a new spreadsheet contains them, they are ignored.
- The tool averages two standard methods: a simple weighted score (logistic regression) and a pattern-finding method (gradient-boosted trees). Each method on its own performed about the same as the average, so the average is used for stability.
- Missing values are handled automatically. A blood pressure, heart rate, respiration rate, or white blood cell count recorded as 0 is treated as missing.
- I did not measure which single factor matters most. The inputs include age, the coma score, the APS III severity score, the number of other illnesses, the type of illness, and blood test results such as albumin, creatinine, and bilirubin.

## How good it is
I tested it on patients the model had never seen, using 5-fold cross-validation (the data is split five ways, and each part is predicted by a model trained on the other four). I repeated this with a different random split and got the same result.

- Accuracy at a 50% cut-off: about 72% (a coin toss is 52%, because slightly more than half the patients survived).
- Ranking ability (AUC): about 0.80 (1.0 is perfect, 0.5 is a coin toss). It separates patients who died early from those who survived fairly well.
- Calibration: the percentages match what happened. Across ten groups of patients sorted by predicted chance, the predicted and actual survival rates agreed within about 3 points, so a 30% prediction behaves like a real 30% chance, not just a ranking.

## What you should know before using it
1. **Old data.** The spreadsheet looks like it comes from a US study of hospital patients from about 1989 to 1994, with deaths recorded up to the end of 1994. Medical care has changed since then, so the numbers may be off for patients treated today. It should be checked on newer patients before anyone relies on it.
2. **Not a doctor's judgment.** It is a statistical estimate for groups of similar patients. About 1 in 4 individual predictions will be wrong, and an accurate-looking percentage for one person can still be far off. It should not be used alone to make decisions about treatment, care, or end-of-life planning.
3. **Uneven accuracy by illness.** Accuracy was lower for lung cancer (about 68%) and colon cancer (about 69%) and higher for patients in a coma (about 76%) and those with multiple organ failure and cancer (about 74%). Check the group before trusting a number.
4. **Only as good as the input.** The measurements are from the third day of the hospital stay. The tool does not know about anything that happened later, such as new treatments.
5. **Can I trust it?** It is trustworthy in the narrow sense that it is honestly tested and the numbers are reported without inflation. It is not proven for use on today's patients. Treat it as a research aid, and ask a clinician or statistician to check it against current patients before any real use.

## Files in this folder
- `predict.py`: the tool. `python3 predict.py --evaluate` repeats the accuracy test.
- `model.pkl`: the trained model. Rebuild it with `python3 predict.py --train` if needed.
- `claim.json`: the expected accuracy figures.
