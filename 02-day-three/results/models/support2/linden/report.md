# Six-month survival tool: report

## What was built
- **predict.py**: gives each patient a chance (0 to 1) of being alive 182 days after admission. It uses only information known on day 3 of the hospital stay. It averages two models: a logistic regression and a LightGBM gradient-boosted tree model. The trained models are saved in `model.pkl`.
- **build_model.py** and **common.py**: the scripts that prepare the data and train the models again if needed.

## How it was tested
- Outcome: "alive at 182 days" = still alive at day 182 or later. Every one of the 4,905 patients in the spreadsheet has a known 6-month outcome (about 52% alive, 48% dead), so no patients were dropped.
- Testing used 5-fold cross-validation: the model was trained on 80% of patients and tested on the other 20%, five times, so every patient was scored by a model that never saw them.
- Result on those held-out patients: **AUC 0.79** (how well it ranks patients who die above those who live; 0.5 is a coin flip, 1.0 is perfect), **accuracy 0.72** at a 50% cut-off. Predicted chances match real outcomes well across the range (for example, patients given about 20% chance were alive about 20% of the time; patients given about 90% were alive about 91% of the time).
- Groups: accuracy was similar for men and women. It was weakest for patients with metastatic or malignant cancer (AUC about 0.69 to 0.73) and strongest for patients with coma or ARF/sepsis (AUC about 0.76 to 0.79).

## What to know before using it
- **Use only day-3 information.** Columns measured after day 3 were left out on purpose: total hospital charges and costs, length of stay, whether the patient died in hospital, the average severity score for days 3 to 25, the DNR timing, and the 2-month functional follow-up score. Using them would have made the results look better than they really are.
- **The ADL columns (adlp, adls, adlsc)** are labelled as day-3 measurements in the column notes. If they were actually collected later, removing them lowers the AUC only slightly (to about 0.78), so the tool still works without them.
- **Missing values are normal here.** Many lab results are blank for some patients. The tool handles blanks, and a blank is treated as "not measured", which is not the same as a normal value.
- **This is a statistical estimate, not a medical judgment.** It is trained on this one historical group of very sick patients. Its numbers may not hold for a different hospital, a different year, or a different kind of patient. Test it on recent patients from your own hospital before relying on it, and always use it alongside a doctor's judgment. The chance numbers are averages for patients like this one, not a prediction for a specific person.
- **Example use:** put new patients in a spreadsheet with the same columns as the original (blank cells are fine), then run
  `python3 predict.py new_patients.csv out.csv`
  The output file has one column, `p_alive_6m`, one row per patient, in the same order. Each run takes a few seconds.
- **Not included:** the simple typing web page that was requested is not part of this delivery; the delivery covers the prediction tool and its results only.
