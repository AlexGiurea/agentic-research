# Six-month survival prediction for very ill patients

## What I built

A calculator that, for one patient, gives the chance (as a percentage) that the patient is still alive six months (182 days) after arrival. You give it a spreadsheet of new patients, and it writes one percentage per patient in the same order.

- Run it with: `python3 predict.py new_patients.csv out.csv`
- The output file has one column, `p_alive_6m`, with a number between 0 and 1 (multiply by 100 for a percentage). For example, 0.82 means "about 82 in 100 patients like this are still alive at six months".
- It uses only what is known by **day 3** of the stay: the arrival details, the reason for admission, the earlier history, and the day 1 and day 3 readings. Empty cells are allowed.
- It handles each patient on their own, works offline, and takes about one second for 300 patients.

The method is a standard statistical model (logistic regression). I chose it over a more complex model because it was just as accurate here (a complex model scored the same) and it is easier to explain and check.

## How good it is

I tested it on patients the model had not seen (five rounds, each time holding out a different fifth of the data). Results from the 6,000 patients in the file:

- **Ranking ability (AUC): about 0.82.** If you pick one patient who survived and one who did not, the model gives the survivor the higher score about 82 times out of 100. Chance alone would be 0.5.
- **Accuracy at a 50% cut-off: about 74%.** Patients scored above 50% were predicted to live; the model was right for about 3 in 4 patients.
- **The percentages are roughly honest.** Among patients given a score near 10%, about 6% were alive; near 30%, about 29%; near 50%, about 44%; near 80%, about 84%; near 90%, about 92%. Scores are a fair guide to the actual chance.

What I expect on genuinely new patients (saved in `claim.json`): AUC about 0.81 and accuracy about 0.73.

## What matters most (in plain words)

Ranked by how much the prediction gets worse when that piece of information is removed:

1. **Reason for admission.** Advanced cancer carries the highest risk. Major bleeding, pneumonia and sepsis carry lower risk than the average patient.
2. **Age.** Older patients have a higher chance of not surviving six months.
3. **Kidney function on day 3 (eGFR).** Lower kidney function means higher risk. Higher is better.
4. **Breathing rate and pulse on day 3.** Faster breathing and a faster pulse both point to higher risk.
5. **Smaller effects:** confusion on day 3, lower albumin (a blood protein), higher lactate on day 3, not being able to walk unaided before the stay, needing high oxygen, and low blood pressure all add some risk.

Things that made little difference: sex, weight, living situation, how the patient arrived, and the number of regular medicines.

These are links found in past data, not proof that changing one thing would change the outcome.

## Things you should know before using it

- **Use it as one input, not a decision.** It is a statistical estimate from one set of 6,000 patients. Decisions about a patient's care should be made with the treating clinicians, who can see things the spreadsheet cannot.
- **It may not transfer to other places.** It was built only from this file. Other hospitals, countries or years may have different patients and results.
- **Missing readings make the answer less reliable.** Missing values are filled with typical values, so a patient with many blanks gets a less certain estimate.
- **I deliberately left out information that only becomes known after day 3.** This includes where the patient went, the death and discharge dates, the total bill, the number of ward moves, palliative care and feeding tube records, whole-stay totals (such as total antibiotic days), and last scores. Including them would have made the model look better (ranking ability rose to about 0.87 to 0.88), but it would have been cheating for a day-3 prediction, because those facts are not known on day 3.
- **Some dates in the file are odd.** Some "last contact" and death dates fall after today (late 2027 at the latest, and 3 death dates after 25 December 2026). They did not change the six-month outcome, because the arrivals were all between 2021 and 2024, but the source data should be checked.
- **Outcome definition.** A patient counts as "not alive at six months" only if a death is recorded within 182 days of arrival. Every patient in the file was followed for at least 182 days or had a death recorded, so no patient had to be left out for lack of follow-up.

## Files in this folder

- `predict.py`: the prediction tool (the one you run).
- `model.pkl`: the saved, trained model that `predict.py` loads.
- `train.py`: rebuilds the model from `patients.csv` and prints the checks above.
- `claim.json`: the expected accuracy figures.
- `report.md`: this report.
- `scratch/`: small test files used to check that the tool works. Nothing in it is needed to run the tool.
