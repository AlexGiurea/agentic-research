# Six-month survival prediction on day 3

## What was built
A small scoring tool that gives each hospital patient a chance (0 to 100%) of being alive six months after day 3 of their stay.

- `python3 predict.py new_patients.csv out.csv` writes one number per patient, in the same order as the input.
- It uses a logistic regression model (a standard, transparent statistical method) trained on the 6,000 patients in `patients.csv`. The fitted settings are saved in `model.json`.
- It runs in well under a second for hundreds of patients, handles empty cells, and scores each patient separately.

## What it uses, and what it deliberately does not use
Only information known by day 3 (day 1 is the arrival day). Examples: age, diagnosis, pulse and breathing on days 1 and 3, blood pressure, oxygen, confusion, kidney function, blood tests taken by day 3, and whether the palliative care team or a feeding tube had come in by day 3.

Left out on purpose, because they are only known later in the stay or after it: lactate peak, nurse hours, antibiotic days, ward moves, mobility score, total cost, where the patient went on discharge, and the discharge and death dates. Including them would make the score look better (AUC about 0.89 in testing), but it would be cheating: those facts are not available on day 3.

## How good it is
Measured on patients the model had not seen during training:

- Ranking ability (AUC): about 0.83 in 5-fold cross-validation and 0.82 when tested on patients who arrived in 2023 after training on earlier ones.
- Accuracy at a 50% cut-off: about 74%.
- Calibration: across ten risk groups, the predicted chance matches the observed rate closely (for example, patients scored around 85% were alive about 86% of the time; those scored around 5% about 3%).
- By main diagnosis, accuracy ranged from about 69% (major bleeding) to 76% (advanced cancer). Men and women performed the same.

The claim saved in `claim.json` is AUC 0.82 and accuracy 0.74.

## Things to know before using it
1. **It is a statistical estimate, not a clinical decision.** About one patient in four is wrongly placed on the wrong side of 50%. Do not use it alone to decide on treatment, limit care, or discharge.
2. **It was learned from one dataset.** The 6,000 patients arrived between January 2021 and January 2024. It has not been checked against other hospitals or other years. Results may differ elsewhere, especially if care or coding practices differ.
3. **Time frame.** I counted six months (182 days) from day 3, as the request says. If "six months" was meant from the day of arrival, the answer changes very little (two days).
4. **Uncertain inputs.** Many patients are missing some values (for example lactate, albumin, CRP, or nutrition score). The model fills these with typical values and records that they were missing. Heavily incomplete records will be less reliable.
5. **Outcome data.** The model uses the death dates in the file. Every patient in the file has follow-up beyond six months, so no one was dropped for being lost to follow-up. The file's dates run to 2027, so please confirm they are real and not a data-entry or export problem.
6. **Not reviewed by clinicians.** No doctor has checked the variables or the results. Someone with clinical and data-protection responsibility should review it before any real use, and patient information should be handled under local rules.
