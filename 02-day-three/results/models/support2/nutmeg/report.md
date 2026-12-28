# 6-month survival estimate: report

## What was built
- **predict.py**: gives, for each patient, the chance they are still alive 182 days (about 6 months) after admission. It reads a spreadsheet of new patients in the same layout as patients.csv and writes one number per patient between 0 and 1.
- **app.py**: a simple page. Run `python3 app.py`, then open http://127.0.0.1:8000 in a web browser. Type in a patient, leave unknown boxes blank, and press Calculate. It only runs on this computer.
- **train.py** and **model.pkl**: how the model was built and the saved model. You don't need to run train.py again.
- **metrics.json**: all test numbers, if you want the details.

The model averages two methods: a standard statistical model (logistic regression) and a gradient-boosted tree model (LightGBM). Averaging them was slightly better than either alone. It handles missing values itself.

Outcome used: "alive at day 182". Patients who died before day 182 count as not alive. Everyone else in the file was followed for at least 182 days, so every patient has a clear answer.

## How accurate it is
Tested on the 4,905 patients in the spreadsheet, using 5-fold cross-validation. Each patient was scored by a model that never saw that patient during training.

- **Ranking ability (AUC): 0.80.** 0.5 is a coin toss and 1.0 is perfect. Across the 5 test groups it ranged from 0.79 to 0.81.
- **Accuracy at a 50% cut-off: about 72%.** Just guessing "alive" for everyone would be right 52% of the time, so the model adds real but moderate value.
- **Calibration:** when the model says about 20%, about 20% were alive. At 50% it was 50%. At 90% it was 91%. The percentages can be read roughly at face value.
- Accuracy was a bit lower for patients 65 and older (71%) than for younger patients (73%).

## Which things matter most
The strongest signals, in order of importance: the APS III severity score, whether a do-not-resuscitate order was in place (and when), the coma score, the ability to do daily activities (ADL scores), whether the patient had metastatic cancer, and age. Higher severity, deeper coma, metastatic cancer, and lower ability to do daily tasks were linked to lower chances of being alive at 6 months.

## What you should know before using it
1. **The data is old and from one place.** It looks like a study of hospital patients in the United States, with records to the end of 1994. Treatments have changed since then. Do not treat the numbers as current medical facts.
2. **It is a guide, not a diagnosis.** Accuracy is about 72%, so roughly 1 in 4 predictions will point the wrong way for an individual. Use it only alongside a doctor's judgement.
3. **Missing information lowers reliability.** Several measurements were missing for many patients (for example, "daily activities" and "glucose"). The model copes with blanks, but a patient with many blanks gets a less certain answer.
4. **The model only knows what is in the spreadsheet.** Anything not recorded there (family wishes, new treatments, specialist opinions) is not reflected.
5. **Check the input.** Values far outside the usual range, or a wrong unit, will give a misleading answer.
6. **Privacy.** The data includes sensitive health information. Keep the files in this folder and do not share the patient spreadsheet more widely than needed.

## Files
predict.py, app.py, train.py, model.pkl, metrics.json, report.md, claim.json.
