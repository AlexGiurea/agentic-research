# Six-month survival estimate: what was built and how far to trust it

## What was built
A tool, `predict.py`, that reads a file of new patients (same columns as `patients.csv`) and gives each patient a number between 0 and 1: the estimated chance they are still alive six months (182 days) after arrival. It writes these numbers to a new file, one per patient, in the same order.

The model is a logistic regression, a simple and transparent statistical method. Its settings are saved in `model.json`, so anyone can see which measurements push the estimate up or down. It uses the information recorded for each patient on arrival and by day 3: age, sex, how they came in, main problem, living situation, walking ability, long-term illnesses, medicines, earlier stays, pulse, breathing, blood pressure, oxygen support, confusion, fever, lactate, kidney function, albumin, haemoglobin, CRP, troponin, falls, weight, dietitian score, and whether the palliative care team or a feeding tube was involved by day 3. Missing values are filled with typical values and are handled for each patient separately.

## How good it is
- Tested on patients who arrived later (2023 to 2024), using a model trained only on earlier patients (2021 to 2022): **AUC 0.82**, **accuracy 0.73** at a 50% cut-off. Predictions were well matched to what happened: patients given an average estimate of 14% were alive 14% of the time, and those given 94% were alive 92% of the time.
- Across all 6,000 patients with random splitting, the results were similar (AUC 0.83, accuracy 0.75).
- For comparison, about half of these patients died within six months, so a guess of "dies" for everyone would be right about half the time. The model is clearly better than that, but it is far from perfect: roughly one prediction in four is wrong at the 50% cut-off.
- It runs in under a second for 300 patients.

## What you should know before using it
1. **These are estimates for groups, not certainties about one person.** An 80% estimate means roughly 8 in 10 patients like this one lived six months, not that this patient will. Do not use it alone to make decisions about treatment, care or resources.
2. **Only trust it for patients like those in the file.** It was built from one set of records, from 2021 to early 2024. If the hospital, the patient mix or the way information is recorded has changed, the results may be less accurate. Check it on recent cases before relying on it.
3. **It does not explain why.** It finds patterns that were linked to survival in the past. Some of those links may reflect care decisions rather than how ill someone was. For example, the palliative care team and feeding tube flags are part of the data, and they are included in the model.
4. **Missing information lowers confidence.** Many patients are missing some values (for example lactate, albumin, CRP or nutrition score). The estimate still works, but it leans more on typical values.
5. **Some dates in the file look wrong.** About 85 "last contact" dates are later than today (25 December 2026), and 3 recorded deaths are dated after today. These could be typing errors or projected dates. They were kept as recorded. Only the death date within 182 days of arrival affects the answer.
6. **Outcomes were clear for everyone.** Every patient either died within 182 days of arrival or has a contact record at least 182 days after arrival, so all 6,000 rows were used and none were dropped for unclear outcomes.

## Files
- `predict.py`: the tool. Run as `python3 predict.py new_patients.csv out.csv`.
- `model.json`: the model's settings. Needed by `predict.py`.
- `claim.json`: expected accuracy on new patients (AUC 0.82, accuracy 0.73).
- `work/train_final.py`: the script that built the model, for anyone who wants to repeat it.
