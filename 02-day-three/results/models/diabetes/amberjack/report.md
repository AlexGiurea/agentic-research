# Chance of being back in hospital within 30 days

**The tool works, but it is only moderately accurate.** It is useful for ranking patients, for example to decide who gets a follow-up call first. It cannot tell you for certain whether one particular patient will come back.

## What you have

- **patient_page.html**: the page where you type in a patient. Double-click it and it opens in your web browser. It needs no internet, and nothing you type is sent or saved.
- **predict.py**: does the same for a whole spreadsheet at once: `python3 predict.py new_patients.csv out.csv`. Keep it in this folder with the `model_` files.

Both give the same answers. I compared them on 6,000 stays, including many with empty cells.

## How accurate it is

I set aside 11,008 stays, about 15% of the spreadsheet, built the tool without them, and then tested it on them. No patient was in both groups.

**Ranking: 0.68** on a scale where 0.5 is guessing and 1.0 is perfect (this score is called AUC). Put simply, take one patient who came back and one who did not: the tool gives the higher chance to the right one about 68 times in 100.

**The percentages can be taken at face value for groups of patients:**

| Tool said | Stays | Average chance given | Actually came back |
|---|---|---|---|
| under 5% | 1,163 | 4% | 3% |
| 5 to 8% | 3,094 | 7% | 6% |
| 8 to 11% | 2,454 | 9% | 11% |
| 11 to 15% | 1,977 | 13% | 13% |
| 15 to 20% | 1,322 | 17% | 19% |
| 20 to 30% | 792 | 24% | 24% |
| over 30% | 206 | 35% | 42% |

**Finding the patients at most risk:**

| If you follow up the... | Of those, came back | Share of all returns you would catch |
|---|---|---|
| 10% with the highest chance | 27% | 23% |
| 20% with the highest chance | 23% | 40% |
| 50% with the highest chance | 16% | 72% |

Overall, 11% came back.

**Do not be impressed by "89% accurate".** If you count a chance above 50% as "will come back", the tool is right 89% of the time. But so is saying "nobody comes back", because 89% don't. The tool almost never goes above 50% (2 stays out of 11,008), so do not use 50% as your cut-off. Choose how many patients you can follow up and start from the top. For example, a cut-off of about 15% picks out the top fifth.

## What to know before using it

- **Low does not mean safe.** Following up the top 20% still misses 60% of the returns.
- **Use it at the end of the stay.** It needs to know where the patient went afterwards. That, the number of hospital stays in the past year, and the diagnoses matter most by far.
- **Fill in those three if you can.** Empty boxes are allowed, but accuracy drops. With one cell in five empty, the 0.68 fell to 0.66.
- **Diagnosis codes must be ICD-9**, the older system your spreadsheet uses. Many hospitals now use ICD-10. The page rejects most ICD-10 codes, but predict.py does not warn you.
- **Try it on your own recent patients first.** I could only test it on this spreadsheet, which has no dates and looks like older US data. Current patients or another hospital may differ, and the percentages could be off.
- **It works less well for older patients**: about 0.64 for ages 70 to 89, against about 0.70 for ages 40 to 69.
- **Patients who died are given 0%**, since they cannot return. This makes the score slightly flattering; without them it is 0.67.
- **Race is not used.** Sex, age and who pays are used, though they add little. For Black and white patients the average chance given was close to what happened. The other groups were too small to check.
- **It shows patterns, not causes.** Changing a box to lower the number does not mean that change would help the patient. It should support a clinician's judgement, not replace it.

## How it was built

The spreadsheet has 73,200 stays by 51,518 patients. I compared three versions of two standard methods; the best was a combination of many small decision trees (LightGBM). A simpler formula-based method scored about 0.01 lower. The final tool was then rebuilt using all the stays, so the test figures above come from a version built on 85% of them. The patient and stay numbers are not used.

To rebuild it, run `train.py` and then `build_page.py` (which uses `page_template.html`). `python3 train.py eval` repeats the test.
