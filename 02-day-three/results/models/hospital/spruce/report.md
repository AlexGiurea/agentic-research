# Report: chance of being alive after six months

## What was built

A calculator that, for each new patient, gives a percentage: the chance that the patient is still alive six months (182 days) after they came into hospital.

- `predict.py` does the calculating. Run it with `python3 predict.py new_patients.csv out.csv`. The output file has one column, `p_alive_6m`, with a number from 0 to 1 for each patient (0.73 means 73%).
- `model.json` holds the settings the calculator uses. It was made by `train_model.py` from the 6,000 patients in `patients.csv`.
- It works on each patient's row separately, and it fills in blank cells with typical values for this group of patients. It runs in well under one second on this data.

The method is a standard statistical model (logistic regression). It was chosen over a more complicated machine-learning model because it was just as accurate, and it is easier to explain which factors count.

## How good it is

- **Overall**: about 3 times in 4 the model puts a patient on the correct side of 50%.
- **Honest test 1 (cross-checking)**: the 6,000 patients were split into 5 groups, and each group was predicted by a model trained on the other four. Accuracy at a 50% cut-off was 74%. The ranking score (AUC) was 0.83. An AUC of 1.0 would be perfect and 0.5 would be guessing.
- **Honest test 2 (later patients)**: the model was trained on patients who came in during 2021 and 2022 and tested on the 2,029 who came in during 2023 and 2024. Accuracy was 73% and AUC was 0.82.
- **Calibration**: when the model says 10%, about 9% of such patients were alive. When it says 90%, about 90% were. The percentages can be read at face value, roughly.

Expect a little lower results on new patients than these numbers. The `claim.json` file records 0.82 for AUC and 0.73 for accuracy.

## What matters most (in plain words)

These are the factors that moved the chance of being alive the most. The list is ordered from strongest to weaker. "Lower chance" means the patient is more likely to die within six months.

1. **Age.** Older patients have a lower chance of being alive at six months.
2. **Main reason for the stay.** Advanced cancer carries the most risk: about 68% of these patients in the data had died within six months. Liver failure is next (about 57%). Major bleeding carries the least risk among the listed reasons (about 41%). Pneumonia, sepsis, stroke, heart failure and kidney failure fall in between (roughly 45% to 48%).
3. **Kidney function on day 3 (eGFR).** Lower kidney function means a lower chance of being alive.
4. **Breathing rate and pulse on day 3.** Faster breathing or a faster pulse on day 3 means a lower chance.
5. **Blood protein (albumin), nutrition score and lactate on day 3.** Low albumin and a low nutrition score go with a lower chance. High lactate goes with a lower chance too.
6. **Days with fever in the first three days.** More days with fever goes with a lower chance.
7. **Could walk without help before the stay.** Patients who could walk had a better chance.
8. **Confused on day 3.** Being confused goes with a lower chance, but the effect is smaller.

Things that matter little or not at all here: sex, how the patient arrived (emergency, planned, or from another hospital), and where the patient lived before the stay.

**Palliative care team and feeding tube.** These are linked to a lower chance of being alive, but they are signs of how ill the patient already is. They do not cause the death, and they should not be used alone to decide anything.

## Things to know before using it

- **It is a guide, not a decision.** Clinical judgement about each patient should come first. The model knows only the numbers in the spreadsheet.
- **It was learned from this hospital's patients, 2021 to 2024.** It has not been tested on patients from other hospitals or other years. Results may be different if care, patient mix or recording methods change.
- **Accuracy is about 3 in 4, so about 1 in 4 predictions will be on the wrong side of 50%.** Individual predictions can be wrong, especially for patients in the middle range (around 30% to 70%).
- **Missing numbers are handled, but make predictions less certain.** Blank cells are replaced with typical values. If many key numbers are missing for a patient, treat the result with more caution.
- **Values need to be entered the same way as in `patients.csv`.** Use the same column names and the same spelling for choices (for example `advanced cancer`, `care home`, `nasal tube`). Values that do not match a known choice are ignored for that column.
- **The model describes groups, not individuals.** A 30% chance means that about 3 in 10 patients like this one were alive after six months, not that this patient will or will not survive.
- **Personal data.** `patients.csv` and the model describe real patients. Keep these files within the approved place where they are stored.
