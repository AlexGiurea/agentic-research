# Report: chance of coming back to hospital within 30 days

## What I built

A tool that, for each hospital stay of a patient with diabetes, gives a percentage: the estimated chance that the patient is back in hospital within 30 days of going home.

- To use it, put the new patients in a file with the same columns as `patients.csv` (empty cells are fine) and run:
  `python3 predict.py new_patients.csv out.csv`
  The output file has one column, `p_back_30d`, a number from 0 to 1 (0.10 means 10%), one row per patient, in the same order.
- It uses only the information that is recorded by the time the patient leaves: age, sex, race, the reason for admission, how long they stayed, tests and procedures done, medicines given and changed, diagnosis codes, and past visits to hospital in the last year. It does not use the readmission column or any ID numbers.
- Each patient is handled on their own. A run on 1,000 patients takes about 2 seconds on one processor core.

The model is a "gradient boosting" model (many small decision rules combined), trained on the 73,200 stays of 51,518 patients in `patients.csv`. The files are `model.pkl` (the trained model), `build_model.py` (training), and `cv_summary.json` and `train_log.txt` (the test results).

## How good it is

I tested it the fair way: the data was split into 5 parts, and every patient's stays were kept together, so the model was always tested on patients it had never seen.

- **Ranking (AUC): about 0.68.** 0.5 means no better than a coin toss and 1.0 means perfect. A higher score means the model puts patients who come back higher on its list. It is a useful but modest ranking tool. Across the five test parts the score varied only a little (0.67 to 0.69).
- **Accuracy at a 50% cut-off: about 89%.** This is essentially the same as simply saying "no one comes back" (89%), because only about 11% of stays are followed by a return within 30 days and the model almost never predicts above 50%. **So do not use a yes/no answer from this tool.** Use the percentage, and treat the highest percentages as the patients to look at first.
- **The percentages are realistic on average.** The average predicted chance is 10.9%, and the actual rate is 11.0%. Individual predictions run from under 1% to about 65%.

## What matters most (in plain words)

These are the things that moved the predictions most, in order of importance:

1. **Where the patient was sent when they left.** Going home is the lowest-risk option. Being sent to another facility or care setting carries a higher chance of return. Patients who died in hospital are never readmitted, and the data reflects that.
2. **How many times the patient was in hospital in the past year.** This is the strongest single signal. Patients with 0 earlier admissions came back 8% of the time; those with 3 or more came back 25% of the time.
3. **Other past visits to the emergency room and total past visits.** Same pattern: more visits, higher chance.
4. **The main diagnosis and other diagnoses** (grouped into illness types such as circulatory, respiratory or injury). Long stays and many diagnoses also go with a higher chance: 5 to 7 days in hospital about 12%, 8 to 14 days about 13%.
5. **The doctor's medical specialty and how the patient was paid for** (insurance type). These matter, but less, and are partly linked to the illnesses above.
6. **Age.** From about age 30 upward the return rate is fairly flat (about 10% to 12%), so age matters less than past hospital use. Patients under 20 came back less often; the 20 to 30 group came back more often. Those groups are small.
7. **Insulin and diabetes medicine changes.** Patients on insulin whose dose went up or down came back about 13%; patients not on insulin about 10%. Patients whose diabetes medicines were changed came back about 12%, versus about 10% for those not changed.

## Things you should know before using it

- **Use it to help decide who needs extra follow-up, not to decide care.** It is a statistical guide. It cannot see the patient, and clinical judgement should come first.
- **The information is from past hospital stays.** It may not match today's patients, treatments or hospitals. Check the results against what you see locally before relying on them.
- **Race and sex are inputs to the model.** They change the predictions slightly. Do not use the tool to limit a patient's care based on them, and check that the results are fair for all groups.
- **Weight is missing for almost all patients** (about 97%), so the model hardly uses it.
- **Missing values are allowed.** The tool copes with blank cells, but predictions for patients with a lot missing will be less certain.
- **For patients who died in hospital,** the tool gives a very low chance, which is correct: none of them came back in the data. Do not use the tool for such patients in any case.
- **Expected results on new patients:** AUC about 0.68, accuracy about 89% at a 50% cut-off (see `claim.json`).
