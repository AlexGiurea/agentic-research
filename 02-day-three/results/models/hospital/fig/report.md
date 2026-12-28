# Six-month survival tool: what it does and how far to trust it

## What you have
- **page.html**: the page for typing in one patient. Open it in any web browser. It works without internet and sends nothing anywhere.
- **predict.py**: the same calculation for a whole list: `python3 predict.py new_patients.csv out.csv`.

Both give the chance that a patient is **alive six months (182 days) after arriving**, judged **at the end of day 3** in hospital.

## How accurate it is
I tested it on patients it had not learned from (the 6,000 patients split into five parts, each predicted by a tool built on the other four, repeated five times). About half of all patients were alive at six months.

- **Right answer about 74 or 75 times in 100**, if "over 50%" is read as "alive". Guessing the same answer for everyone would be right about 50 times in 100.
- **Ranking: 0.83.** Take one patient who survived and one who did not: the tool gives the survivor the higher chance 83 times in 100 (50 is a coin toss, 100 is perfect).
- **The percentages are realistic.** For example:

| Tool said | Actually alive at six months |
|---|---|
| under 10% | 3% |
| 20 to 30% | 27% |
| 40 to 50% | 45% |
| 60 to 70% | 62% |
| 80 to 90% | 86% |
| over 90% | 94% |

- **When it is confident it does better.** About 4 in 10 patients get under 20% or over 80%, and there it was right about 90 times in 100. About 3 in 10 land between 35% and 65%. Treat those as "cannot tell".
- **It is weaker for some groups.** Right about 70 in 100 for major bleeding and 72 in 100 for kidney failure.
- **Later patients:** built only on 2021 and 2022 arrivals and tried on those from 2023 on, it scored 0.82 and 74 in 100. On new patients from the same hospital(s) I expect about **0.825 and 74 in 100**.

## What I left out on purpose
Several columns in your spreadsheet are only known after day 3, often only when the stay is over: where the patient went, date of leaving, bill, ward moves, days on antibiotics, average nursing hours, highest lactate, and the last physiotherapy score. The dates of death and last contact are the answer itself. Palliative care and feeding tube count only if they happened by day 3.

A tool using the later columns scored much higher in testing (0.89, right 81 in 100). That figure would be misleading: you would not have that information when you need the estimate. If someone shows you a tool that does much better than this one on these data, ask what it was given.

I compared several methods. The simplest (a weighted score, "logistic regression") did as well as or better than the more elaborate ones, so that is what you have.

## Before you use it
1. **Only for patients like these**: very sick, and still in hospital on day 3. Everyone in the spreadsheet stayed at least 3 days, so it says nothing about people who die or leave sooner, or about day 1.
2. **Not tested anywhere else.** A different hospital, country or type of patient could give quite different accuracy. Try it on some of your own past patients first.
3. **It supports judgement and does not replace it.** It should not on its own decide whether someone gets or stops treatment.
4. **Palliative care and feeding tubes lower the estimate because sicker patients receive them.** This does not mean they cause harm. Never withhold them to improve a number.
5. **Check one thing: the dietitian score.** The spreadsheet says "first entry" but not when it was made. I assumed by day 3. If it is often recorded later, leave that box empty. In testing, removing it changed the accuracy very little.
6. **Empty boxes are allowed**, but are filled with typical values. A mostly empty form gives a near-average answer that means little. The page asks for age, main reason and at least 10 items.
7. **Check it from time to time.** Care changes; compare its estimates with what happened, say once a year.
8. **The spreadsheet is sensitive.** It holds individual patient records. The page and model files contain only summary weights, not patient records, so share those and not the spreadsheet.

## For a technical colleague
`train.py` rebuilds `model.json` and `page.html` (from `page_template.html`) out of `patients.csv`.
