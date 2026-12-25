# Will this patient be back in hospital within 30 days?

## What you have
- **page.html**: double-click it to open it in a web browser. Type in a patient and it shows the chance. It works without internet and sends nothing anywhere.
- **predict.py**: for a whole spreadsheet of new patients, in the same layout as yours: `python3 predict.py new_patients.csv out.csv`

The page and the tool give the same number for the same patient. I checked the page's calculation against the tool's on 2,000 patients, but I did not try the page itself in a web browser, so please open it and try a patient or two.

## How good is it?
**Modest. It is useful for deciding whom to look at first, not for saying who will come back.**

About 11 in 100 stays in your data were followed by a return within 30 days. I tested by hiding a quarter of the patients, building the model on the rest, and predicting the hidden ones, four times over.

| If you follow up the patients with the highest scores | Share of them who came back | Share of all returns you reach |
|---|---|---|
| Top 5% | 30 in 100 | 14% |
| Top 10% | 26 in 100 | 23% |
| Top 20% | 21 in 100 | 39% |
| Picking at random | 11 in 100 | same as the share you pick |

- **Ranking score (AUC): about 0.67.** Given one patient who came back and one who did not, it scores the right one higher about 2 times in 3. A coin toss is 1 in 2.
- **Accuracy: 89%, but do not be impressed.** Saying "nobody will come back" is also 89% accurate. At a 50% cut-off the tool flagged only 69 of 73,200 stays, and 41 of those came back. To act on it, use a lower cut-off or follow up as many of the highest scores as you have time for.
- **The percentages matched reality well in testing.** Where it said about 26%, about 26% came back; where it said about 4%, about 4% did.

## Before you use it
- **Empty boxes weaken it.** With about 30% of boxes empty the ranking score fell to about 0.64, with 60% empty to 0.60, and with nearly all empty to 0.55. A number from a few boxes says little.
- **Fill it in at discharge.** It uses things such as where the patient went and how long they stayed.
- **It has only been tested on your spreadsheet.** A different hospital, period or way of recording could make it worse. Check it against your own recent patients first.
- **"Back in hospital" means whatever your spreadsheet recorded.** Returns to hospitals that do not share records may be missing.
- **It shows patterns, not causes.** Changing something in the form does not tell you what would happen if you changed the patient's care.
- **It uses race, sex, age and payer.** I did not check whether it works equally well for each group. Do that before it affects who gets care, and decide whether those items should be used at all.
- **Patients recorded as having died are given 0%.**
- **Your spreadsheet holds patient-level records.** page.html contains the model's summary numbers, not patient rows.

## How it was built
It averages two standard methods: a weighted checklist (logistic regression) and many small decision trees (LightGBM). In testing, the checklist alone scored 0.665, the trees 0.661 and the average 0.667, so the gain from combining is very small. I also started a wider comparison with other methods, but it ran out of time before giving results, so I cannot say this is the best possible method.

Patient and visit ID numbers are not used. To rebuild the model and the page: `python3 train.py` (needs common.py, page_template.html and patients.csv).
