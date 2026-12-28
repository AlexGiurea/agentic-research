# Report: chance of being back in hospital within 30 days (diabetes patients)

## What I built

A computer model that looks at one hospital stay for a patient with diabetes and gives a percentage: the chance that the patient comes back to hospital within 30 days. The model learned from the 50,424 hospital stays in `patients.csv`. About 9 in every 100 stays in this data were followed by a return within 30 days.

To use it on new patients, put their details in a file with the same columns as `patients.csv` (leave any box empty if you don't know it), then run:

    python3 predict.py new_patients.csv out.csv

The file `out.csv` has one line per patient, in the same order. The number is the chance as a fraction: 0.10 means 10 in 100. Multiply by 100 to get a percentage. Each patient is scored separately, and the run takes a few seconds.

Files in this folder:
- `predict.py` - the tool you run.
- `model.txt`, `features.json` - the saved model it uses.
- `train.py` - the script that built the model (only needed if the model is rebuilt).
- `claim.json` - the honest expected results.
- `scratch/metrics.json` - the detailed test numbers.

## How good it is

I kept about 1 in 5 stays aside as a test. The model never saw those during training.

- **Ranking (AUC): about 0.67.** On a scale where 0.5 means guessing and 1.0 means perfect, this is a weak but real signal. It is better than guessing, but it is far from reliable for any one patient.
- **Accuracy at a 50% cut-off: about 91%.** This looks good but is misleading. Almost everyone is not readmitted, so a model that always says "no" is also about 91% accurate. At the 50% cut-off this model says "yes" to almost nobody, so it is not useful as a yes/no tool.
- **Percentages are roughly right on average.** When grouped into tenths by risk, the predicted and actual rates match closely. For example, the top tenth of predicted risk averaged 20.5% predicted and 22.8% actual, against 8.9% for all patients.
- **Practical use:** the model is best at sorting patients into "higher" and "lower" chance. Patients in the top tenth of scores had about 2.5 times the average return rate. It should not be used alone to decide treatment, discharge or care.

## Things to know before using it

1. **The model is weak for single patients.** Many patients with a high score are not readmitted, and many who return have a low score. Use it to help decide who to look at more closely, not to make a decision about one person.
2. **Possible over-optimism.** The file has no patient ID, so I could not check whether the same person appears more than once. If the same person has several stays, the test results may be somewhat too good. Expect real results to be a little lower than the numbers above.
3. **Results differ between groups.** Tested on groups with at least 200 stays, the ranking was a bit better for men (0.68) than women (0.66), and for patients aged 30-40 (0.75) than 80-90 (0.64). Very old patients aged 90-100 scored only about 0.51. Race groups were small; the Hispanic group (215 stays) scored 0.57. Check the model on your own patients before relying on it for any group.
4. **Old data.** The records use older diagnosis codes (ICD-9) and come from US hospitals. They may not match today's patients or other countries.
5. **Missing information is normal.** Weight is blank for most patients, so it was not useful. Empty boxes are allowed; the model treats them as "not known".
6. **Not a diagnosis or a guarantee.** This is a statistical estimate from past records.

## What matters most (in plain words)

The model's ranking of the factors, from most to least important, with what the data showed:

1. **Where the patient was sent when they left hospital last time.** Going home alone was linked to a lower chance of return than going to a care facility or other place (about 7% for going home vs about 14% for some other destinations). This is one of the strongest signals.
2. **How many times the patient was in hospital in the past year.** This matters a lot. Patients with no earlier stays returned about 8% of the time; those with 1 earlier stay about 13%; 2 about 18%; 3 or 4 about 25-27%.
3. **Main diagnosis (the illness the stay was for).** Some illnesses carry more risk than others. For example, patients whose main reason for admission was a "supplementary" code had about 13%, while patients with a breathing (respiratory) main diagnosis had about 7%.
4. **The medical specialty of the admitting doctor.** This is a broad pattern rather than a direct cause.
5. **Number of lab tests and of different medicines given.** Stays with more tests and medicines tended to have higher return rates.
6. **Days in hospital this time.** Stays of 1-2 days: about 7% returned. Stays of 8 days or more: about 12%.
7. **Age.** Younger patients (under 40) returned about 6% of the time; patients aged 80-90 about 10%.
8. **Insurance type, how the patient was admitted, and the type of admission.** These matter a little.
9. **Diabetes medicines (insulin and others).** These matter only a little on their own. Blood sugar test results (HbA1c, glucose) mattered less than expected.

Sex and race had little effect on the overall score.

## Expected results on new patients

`claim.json` says: about 0.66 for the ranking score (AUC) and about 0.90 for accuracy at the 50% cut-off. The accuracy figure is the same as always guessing "no", so the ranking score is the one to look at.
