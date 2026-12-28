# How likely is a patient to be alive in six months?

## The short answer
I built a tool that gives each patient a chance, from 0 to 1, of being alive six months (182 days) after arriving. It uses only what is known by the end of day 3.

**You can trust it as a rough guide for groups of patients. Do not rely on it alone to decide anything about one person.** With a simple "more likely alive or not?" answer, it is right about 3 times out of 4. That also means it is wrong about 1 time in 4. Guessing would be right about half the time, because half of your patients (3,016 of 6,000) were alive at six months.

## How good it is
I tested it repeatedly on patients it had not seen while learning.

- **Right answers at a 50% cut-off:** about 74%.
- **Ranking:** given one patient who lived and one who died, it gives the higher chance to the right one about 83% of the time (AUC 0.83).
- **Later patients:** when it learned only from 2021-2022 and was tested on arrivals from 2023 on, it did slightly worse: 73% right, AUC 0.82.

The percentages mean what they say:

| The tool said | Patients | Actually alive at six months |
|---|---|---|
| under 10% | 630 | 3% |
| 20-30% | 590 | 28% |
| 40-60% | 1,144 | 51% |
| 70-80% | 691 | 74% |
| over 90% | 469 | 94% |

An answer between 40% and 60% really means "we can't tell". About 1 in 5 patients fall there. Even "over 90%" is wrong for about 1 patient in 17.

## What it uses
It is a simple scoring formula. The strongest signs of a lower chance are older age, poor kidney function, advanced cancer, fast breathing and pulse, low albumin, high lactate, confusion, and having had a feeding tube or a palliative care visit by day 3. These are patterns, not causes: a feeding tube, for example, is a sign of being very ill.

## What I left out on purpose
Much of your file was only known after day 3. Using it would make the tool look better on paper and fail in real use. I left out:

- highest lactate, antibiotic days, nursing hours, ward moves, total cost, the last physiotherapy score, where the patient went, and the leaving, death and last-contact dates;
- palliative care visits and feeding tubes that came **after** day 3. The yes/no columns cover the whole stay, so I used the dates to keep only those that happened by day 3;
- the dietitian score, because the file does not say which day it was entered. Leaving it out made almost no difference.

## Before you use it
- **It must not be used to decide who gets treatment.** It learned from what happened under the care people received, including any decisions to limit care. A low number does not mean treatment won't help. A doctor who knows the patient should always be involved.
- **Only for patients still in hospital on day 3.** Everyone in your file stayed at least that long. It says nothing about people who died or went home sooner.
- **Six months is counted from the day of arrival,** not from day 3.
- **Your file may not include everyone.** Patient numbers run to about 10,200 but only 6,000 are present, and every patient without a death date was followed for at least 200 days. If people were left out because contact was lost, the real results could differ. Ask whoever made the file how patients were chosen.
- **It is untested elsewhere.** The patients arrived from 2021 to early 2024. Try it on recent patients from your own hospital first, and check it again every year or so.
- **Less sure for some groups.** It was right about 70% of the time for major bleeding, against 77% for advanced cancer.
- **Empty cells are fine,** but the more that are missing, the vaguer the answer. A nearly empty row just gets a middling number (about 0.56), which tells you nothing.

## How to run it
`python3 predict.py new_patients.csv out.csv`

Keep `predict.py`, `features.py` and `model.joblib` together in the same folder. `train.py` is only needed to rebuild the tool from `patients.csv`.
