# Six-month survival tool: short report

## What you have

- **page.html**: double-click it to open it in a web browser. Type in a patient and the percentage appears, with the things that move it most. Leave anything you don't know empty. It works without internet and sends nothing anywhere.
- **predict.py**: scores a whole spreadsheet at once: `python3 predict.py new_patients.csv out.csv`

## How accurate it is

I set aside 981 of your 4,905 patients (your file has 4,905 rows, not about 6,000), built the tool on the rest, and then tested it on those 981.

| Question | Result on the 981 |
|---|---|
| Right "alive / not alive" call, using 50% as the line | **73 in 100** (likely range 70 to 76) |
| Always guessing "alive", for comparison | 52 in 100 |
| Given one patient who survived and one who did not, how often the survivor gets the higher number (called "AUC") | **81 in 100** (likely range 79 to 84) |

A second test, repeated over the other 3,924 patients, gave 72 and 80. **For new patients like these, expect about 72 and 80.** The test on 981 was probably a little lucky.

The percentages also mean roughly what they say. The test patients, split into five equal groups from lowest to highest estimate:

| Tool said, on average | Actually alive at six months |
|---|---|
| 12% | 12% |
| 35% | 35% |
| 54% | 54% |
| 71% | 70% |
| 85% | 89% |

It is still wrong about one time in four. A "70%" patient dies within six months about 3 times in 10. It cannot say which ones.

## What matters most

In order of how much the tool relies on each:

1. **How sick the body is right now** (the APS severity score). By far the biggest.
2. **How much help the patient needs with daily activities.**
3. **How deep a coma is.**
4. **Cancer**, especially if it has spread.
5. **A do-not-resuscitate order.**
6. **Age**, the day of the hospital stay, and the main illness.

Single lab results added little once these were known. These are patterns in past patients, not proven causes. Some items also overlap, so one can look less important because another carries the same information.

## Before you use it

- **The data is old.** It appears to be from a well-known American study of very ill hospital patients (SUPPORT), with follow-up ending in 1994. Treatment has changed, so today's numbers may well be different.
- **It has only been tested on patients from the same file.** It could do worse at your hospital. Before relying on it, try it on recent local patients whose outcome you know.
- **Do not use it alone to decide on care.** In particular, a do-not-resuscitate order lowers the estimate. That partly reflects decisions people made about treatment. Using a low number to justify such an order would be circular.
- **It uses information from day 3 of the study**, including lab results. It is not meant for the moment of arrival.
- **Blanks make it less accurate.** With about 2 in 10 items empty, the test results fell to 71 and 79. With half empty, 70 and 76. A number based on only one or two items is a very rough guess.
- **Race and income are inputs** because they were in the file. They made almost no difference in testing, but you may not want them in a medical tool. Leaving them empty is fine.
- **Patient privacy.** Your spreadsheet holds health information. page.html contains the fitted model but no list of patients; still, check your hospital's rules before sharing it.

## How it was built (for a technical reader)

The estimate is the plain average of four models: logistic regression, LightGBM, XGBoost, and a LightGBM model of the risk of death in successive time periods up to day 182. Each was trained on the records plus a copy with random cells emptied. The outcome columns (`death`, `d.time`) are never used as inputs. Methods were compared by 5-fold cross-validation on 80% of patients; the other 20% was scored after the choice was made. The final model is then fitted on all patients, so it was not itself re-tested. Plain logistic regression was nearly as good (AUC 0.795 against 0.798 for a four-model average in the comparison), so the extra complexity buys little.

`python3 train.py` rebuilds the model and writes the test results to results.json (about 8 minutes). `python3 build_page.py` then rebuilds the page. The page and predict.py were checked to give the same answers on 150 test rows.
