# Six-month survival tool: short report

## What you have
- **predict.html**: the simple page. Double-click it to open it in a web browser, type in a patient, and read the chance. It needs no internet and sends nothing anywhere. It gives no estimate until age, main reason for the stay and at least 10 items are filled in.
- **predict.py**: does the same for a whole list: `python3 predict.py new_patients.csv out.csv`

## How accurate it is
Each of the 6,000 patients was scored by a version of the tool that had not learned from that patient. About half (50%) were alive after six months, so pure guessing would be right about half the time.

| Measure | Result |
|---|---|
| Right answer (calling "alive" when the chance is over 50%) | about 75 in 100 |
| Picking the survivor out of one survivor and one non-survivor | about 83 in 100 (AUC 0.83) |
| Learned from 2021-2022, tested on 2023-2024 patients | 73 in 100 right, AUC 0.82 |

**The percentages can be read at face value** for patients like these:

| Tool said | Patients | Actually alive |
|---|---|---|
| under 10% | 649 | 3% |
| 20-30% | 592 | 26% |
| 50-60% | 596 | 55% |
| 70-80% | 686 | 74% |
| over 90% | 498 | 93% |

- When the tool is confident (under 20% or over 80%, about 4 patients in 10) it is right about 90 times in 100.
- In the middle (35% to 65%, about 3 in 10) it is right only about 57 times in 100, not much better than a coin toss. Read these as "cannot tell".
- It is weaker for major bleeding (70 in 100 right) and planned admissions (72 in 100).

## What it uses
Only what is known by day 3 (day 1 is the day of arrival). Age, kidney function, advanced cancer, a feeding tube, palliative care involvement, breathing rate and pulse on day 3 weigh most.

Your spreadsheet also holds things that are only known later: where the patient went, the bill, length of stay, highest lactate, antibiotic days, nursing hours, ward moves and the last physiotherapy score. **I left all of these out.** A tool using them could look more accurate in testing but could not work on day 3. Palliative care and feeding tube count only if dated day 1, 2 or 3.

I compared several methods. A simple, well-established one (logistic regression) did at least as well as the more elaborate ones, so I used it.

## Before you use it
1. **It is not a basis for withdrawing or withholding treatment.** About 1 in 9 of those given over 80% died within six months (137 of 1,222), and some given very low chances lived.
2. **It partly repeats what staff already think.** A palliative care visit or a feeding tube lowers the estimate because such patients were sicker. It does not mean these cause death, and changing them on the page does not show what would happen if you changed the care.
3. **Check one assumption: the dietitian score.** The spreadsheet gives no date for it. The pattern in the data suggests it is taken early, so I used it. If it is often recorded after day 3, leave it empty, and expect the accuracy above to be somewhat optimistic.
4. **Tested only on your own patients.** Another hospital, or changed treatments, could make it less accurate. Check it against real outcomes before relying on it, and again from time to time.
5. **Missing information makes it less reliable.** It still gives a number; an entirely empty row in predict.py gets about 58%, which means nothing. The accuracy figures apply to patients with about as much filled in as in your spreadsheet.
6. **Units must match your spreadsheet.** For lists, keep the same column names and spellings, and include `arrival_date` and the two `..._date` columns, or palliative care and feeding tube are treated as unknown.
7. Every patient in your data was still in hospital on day 3, so it says nothing about patients who die or leave before then.
8. I checked that the page's calculation matches predict.py, but I could not try the page in a real web browser. Try a few patients first.

To rebuild after updating the spreadsheet: `python3 train.py` (uses features.py and page_template.html; it rewrites model.json and predict.html).
