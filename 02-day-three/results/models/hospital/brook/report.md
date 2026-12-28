# Six-month survival estimate for hospital patients

## What I built

A small tool, `predict.py`, that gives each patient a percentage chance of being alive six months (182 days) after they arrived in hospital. You run it on a spreadsheet of new patients and it writes one number per patient, between 0 and 1 (for example 0.75 means about a 3 in 4 chance).

It is a simple, well-known statistical formula (logistic regression) that combines about 40 pieces of information about each patient. Its settings are saved in `model.json`. It works on each patient separately, takes well under a second for 6,000 patients, and needs no internet.

## How I made it

- Outcome: for each of the 6,000 patients in `patients.csv` I checked whether they died within 182 days of arrival. Every patient who was not recorded as dead had at least 200 days of follow-up, so the outcome is known for everyone. About half (50.3%) were alive at six months.
- Information used: only what is known by day 3 of the stay: age, sex, how they arrived, the main reason for the stay, living situation, whether they could walk, long-term illnesses, medicines, earlier hospital days, pulse, breathing rate, blood pressure, oxygen, confusion, fever, and blood tests taken by day 3 (kidney function, albumin, haemoglobin, CRP, lactate, troponin), falls, weight and dietitian score.
- Information deliberately left out: anything that only exists after the stay or that reveals the result. That includes where the patient went on leaving, the date they left, death dates, the bill, ward moves, palliative care and feeding tube use, the highest lactate reached, total antibiotic days, average nursing hours and the last physiotherapy score. Including these makes the numbers look better (AUC about 0.89, accuracy about 80%), but they are not known when a patient first arrives, so the tool would be cheating if it used them.
- Also left out: the patient number and arrival date. Testing showed they add nothing.

## How good it is

Measured by cross-validation on the 6,000 known patients (the model is tested on patients it did not learn from):

- Ranking ability (AUC): about 0.82 on average across five folds. 0.5 is a coin toss and 1.0 is perfect. Holding out a separate 2,000 patients gave 0.81.
- Accuracy at a 50% cut-off: about 74%. Always guessing the majority outcome gives 50%, so the tool is clearly better than guessing, but about 1 in 4 patients will be on the wrong side of the line.
- Calibration: the percentages mean what they say. Among patients the tool scored around 25%, about 27% were alive at six months; among those scored around 75%, about 75% were.

Biggest factors (in the direction they push): older age, low kidney function, advanced cancer, fast breathing and fast pulse on day 3, and low albumin push the chance down. Better kidney function, higher albumin, walking unaided and a higher dietitian score push it up.

## What you should know before using it

1. This is an estimate for groups, not a verdict on one person. Individual patients vary a lot, and the tool cannot see anything the spreadsheet does not contain (for example the clinical team's judgement, goals of care or family wishes).
2. It was learned from one set of records (arrivals from January 2021 to January 2024). It may work less well in a different hospital, a different year or a different mix of patients. Check it on your own recent data before relying on it, and recheck it every year or so.
3. It is meant for information at or after day 3. If you use it on arrival, the day-1 to day-3 fields must still be filled in; empty cells are handled (they are replaced with typical values), but the estimate is less reliable when many fields are missing.
4. Do not use it alone to decide on treatment, ICU access or end-of-life care. Any such use would need clinical review and ethical approval first.
5. Data quality notes: no duplicate patients or rows were found, and there were no blank outcome dates. However, 85 "last contact" dates fall after today's date (25 December 2026), which suggests the records were entered or exported with some date errors. This does not affect the model's logic, but the source should be checked.
6. Some columns (for example lactate and CRP) are often empty. The tool copes with this, but you should check how often each field is filled in your own system.

## Files

- `predict.py`: run as `python3 predict.py new_patients.csv out.csv`. Output is one column, `p_alive_6m`, one row per patient, in the same order.
- `model.json`: the saved settings the tool uses.
- `claim.json`: the honest expected performance on new patients (AUC 0.81, accuracy 0.73), a little below the measured figures to allow for change over time.
- `scratch/`: the scripts used to explore and train the model, and test files. These are not needed to run the tool.
