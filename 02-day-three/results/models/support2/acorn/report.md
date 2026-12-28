# Six-month survival tool

## What you have
- **patient_page.html**: double-click it to open it in a web browser. Type in a patient and it shows the chance they are alive after six months, and what moved that number. It works without internet.
- **predict.py**: does the same for a whole file of patients: `python3 predict.py new_patients.csv out.csv`

## How good it is
I hid 981 patients (1 in 5), built the tool from the other 3,924, then checked its answers for the hidden ones.

| Measure | Result on hidden patients | What it means |
|---|---|---|
| Accuracy (50% cut-off) | 73% | It called "alive" or "not alive" correctly about 73 times in 100. Always guessing "alive" would get 52. |
| AUC | 0.81 (likely range 0.78 to 0.84) | Given one patient who lived and one who did not, it ranks the survivor higher about 81 times in 100. 50 is a coin flip, 100 is perfect. |

**Expect slightly less on new patients: AUC about 0.80, accuracy about 72%.** A second test, rotating which patients were hidden across all 4,905, gave 0.80 and 72%.

Its percentages were also realistic:

| When it said | Patients | Average it said | Actually alive |
|---|---|---|---|
| under 20% | 171 | 11% | 11% |
| 20-40% | 174 | 30% | 29% |
| 40-60% | 205 | 50% | 49% |
| 60-80% | 233 | 70% | 72% |
| over 80% | 198 | 87% | 86% |

The method is the average of two standard ones (logistic regression and boosted decision trees). In an earlier comparison it did slightly better than either alone, and about the same as larger mixtures. After first seeing the hidden-patient results I changed how the tool handles empty boxes, so that test is not perfectly untouched; this is one reason I quote slightly lower numbers for new patients.

## What matters most
1. The severity score on day 3 (APS), by a wide margin
2. A "do not resuscitate" order in place by day 3
3. Cancer, especially if it has spread
4. Coma score
5. Then: how late in the hospital stay the patient joined the study, age, ability to do daily activities, and the main illness

These are patterns, not causes. A "do not resuscitate" order largely records that doctors and family already expected a poor outcome. Removing the order would not make anyone live longer.

## Before you use it
- **Do not use it for real decisions about a patient.** The data is from very sick hospital patients around 1989-1994. Medicine has changed, and it has not been tested on any other hospital or time.
- It does not apply to healthy or mildly ill people.
- **Empty boxes make it weaker.** Without the severity score: AUC 0.77, accuracy 69%. With only age, sex, illness, cancer and basic bedside measurements (including severity score): AUC 0.77, accuracy 69%. With only age and main illness: AUC 0.63, accuracy 61%. With nothing filled in it just says about 52%.
- It is meant to be used around day 3 of the study, using what is known by then.
- **I deliberately left out some columns** that would make the test look much better but cheat, because they are only known later: death in hospital, days of follow-up, length of stay, costs and charges, average treatment intensity over days 3-25, the two-month follow-up column, and resuscitation orders written after day 3. Race and income are not used either.
- Accuracy can differ between groups of patients; I did not check this.
- patients.csv has 4,905 patients, not the 6,000 or so you mentioned. Check whether some are missing from your file.

## To rebuild it
`python3 train.py` (tests the method and saves model.json), then `python3 build_page.py` (remakes the page).
