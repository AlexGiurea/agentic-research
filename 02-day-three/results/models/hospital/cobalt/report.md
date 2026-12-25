# Chance of being alive after six months

## In short
I built a small program that gives each new patient a percentage: the chance of being alive six months (182 days) after coming in. It learned from your 6,000 patients, about half of whom (50.3%) were alive at six months.

**It is useful, but it is often wrong about individual people.** If you read "over 50%" as "will be alive", it is right for about 74 in 100 patients. Guessing would be right for about 50. Please use it to support a conversation, never to decide on its own who gets care.

## When to use it
**Use it at the end of day 3 in hospital.** It needs the day 3 blood tests and observations. Everyone in your list was in hospital until at least day 3, so it does not suit people on day 1, or people who died or left before day 3.

## What matters most
Share of your patients alive after six months:

| | Lower chance | Higher chance |
|---|---|---|
| **Age** | over 80: 29% | 60 or younger: 73% |
| **Kidney function (eGFR), day 3** | 30 or less: 10% | over 90: 81% |
| **Main illness** | advanced cancer: 32%, liver failure: 43% | major bleeding: 59%, pneumonia: 55% |
| **Feeding tube by day 3** | yes: 24% | no: 53% |
| **Palliative care team by day 3** | yes: 24% | no: 53% |
| **Breaths per minute, day 3** | over 25: 28% | 16 or fewer: 67% |
| **Lactate, day 3** (a blood sign of strain) | over 4: 21% | 1.5 or less: 63% |
| **Albumin, day 3** (a blood protein) | 25 or less: 25% | over 35: 72% |

- Age, main illness and kidney function matter most. The two "by day 3" events come next.
- Smaller signs of a lower chance: fast pulse, low blood pressure, confusion, fever, a poor nutrition score, falls, and not walking unaided.
- Being a man or a woman made almost no difference.

These things **go together with** living or dying; they do not prove a cause. A feeding tube or the palliative care team is usually given to people who are already very ill. The table does **not** mean that withholding them would help anyone.

## How good it is
I tested it on patients it had not seen while learning.

- **Right or wrong at the 50% line:** about 75 in 100 were right in the main test. When it learned from earlier patients and was tested on later ones, it was 73 to 74 in 100. I expect about **74 in 100** on new patients.
- **Putting people in order:** take one patient who lived and one who died. It gives the higher percentage to the one who lived about **83 times in 100** (this is the "AUC", 0.83).
- **Do the percentages mean what they say?** Yes, quite well:

| The program said about | Really alive |
|---|---|
| 5% | 3% |
| 25% | 26% |
| 45% | 44% |
| 65% | 63% |
| 85% | 84% |
| 94% | 94% |

So "65%" means that of 100 similar patients, about 65 would be alive. It cannot say which ones. Even "94%" means about 6 in 100 die.

## What to know before using it
1. **I left out some columns on purpose.** Where the patient went, total cost, ward changes, days on antibiotics, nursing hours, highest lactate and the last physiotherapy score are only complete later in the stay. Some nearly give away the answer ("left to: died"). Using them would look better on paper but fail for a real new patient.
2. **Feeding tube and palliative care count only if dated day 1 to 3.** Please fill in those dates and the arrival date. A later date is treated as "not by day 3".
3. **The first dietitian score has no date.** I assumed it is known by day 3. If it is not, leave it empty; the program loses very little.
4. **Empty cells are allowed.** The program estimates them from the patient's other values, and the answer is then less sure. With a further 15% of cells emptied, results were only slightly worse.
5. **Two odd things in your list, worth checking with whoever made it.** 85 patients have a last contact date that is still in the future (after 25 December 2026), three of them a death date. This does not change who counted as alive at six months. Also, patients with "kidney failure" have about the same kidney function values as everyone else, which is surprising. Because kidney function matters a lot here, please check that column.
6. **It knows only patients like yours,** who came in between January 2021 and January 2024. Another hospital, or changed care, could make it less accurate. Have a doctor review it, and compare its answers with what really happens, before relying on it.

## How to run it
Save the new patients as a file with the same columns as your list, and keep all the files in this folder together. Someone comfortable with computers can then type:

`python3 predict.py new_patients.csv out.csv`

`out.csv` has one number per patient, in the same order. For example, 0.65 means 65%.

*Files: `predict.py`, `features.py` and `model.json` are needed to run it. `train.py` rebuilds it and repeats the tests.*
