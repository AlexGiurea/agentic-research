# Chance of being alive six months after arrival

## Can you trust it?

As a rough guide, yes. As the basis for a decision about one person's care, no, not on its own.

## What I built

A program that reads details about a patient and gives a number between 0 and 1. For example, 0.70 means that of 100 similar patients, about 70 were alive six months (182 days) after arriving. It learned from your 6,000 patients, about half of whom were alive at six months. I used a simple, standard method (logistic regression). It did slightly better than the more elaborate ones I tried.

**Use it at the end of day 3 of the stay.** It is built on what is known by then.

To run it: `python3 predict.py new_patients.csv out.csv`

## How good it is

I tested it on patients it had not learned from.

- **Telling patients apart: 0.83 out of 1.** Take one patient who survived and one who did not. The program gives the survivor the higher number about 83 times in 100. A coin toss would manage 50.
- **Yes/no answers: about 75 in 100 correct**, if you read above 0.5 as "will be alive". So about 1 in 4 is wrong.
- **The numbers mean what they say**, on your patients:

| Program said | Actually alive at six months |
|---|---|
| about 5% | 3% |
| about 15% | 17% |
| about 43% | 43% |
| about 73% | 70% |
| about 94% | 93% |

It worked about equally well on the latest 1,200 patients when it had learned only from earlier ones.

## Things to know before using it

1. **I left out information that would have made it look better than it is.** Your file includes things only known later: where the patient went afterwards, the bill, the date of death, the last physiotherapy score, the highest lactate, total antibiotic days, average nursing hours and the number of ward changes. Including just some of these raised the 0.83 to about 0.89, but you would not have them when you need the answer. Palliative care and feeding tubes are counted only if they started by day 3.
2. **Please check two timings with someone at the hospital.** I assumed the dietitian's "first" score is taken by day 3 (it makes very little difference). I also assumed that the columns marked "day 3" really are recorded by then.
3. **Earlier than day 3 it is much worse.** With the day-3 information left blank, it dropped to 0.75, about 67 in 100 correct, and the numbers ran somewhat too hopeful. It will still give an answer when cells are empty, even for a completely empty row (about 0.5), so an answer does not mean there was enough information.
4. **It only knows patients like yours**: people who stayed at least 3 days with one of the eight listed main problems. I could not test it at another hospital, and it may be worse there or as treatment changes.
5. **It does not say why, and it does not say what to do.** A low number does not mean treatment is pointless. For instance, patients seen by the palliative care team died more often, most likely because they were already very ill, not because of the team.
6. **Some dates in the file look wrong.** Some are later than today (25 December 2026). Ask whoever supplied the file whether the dates were deliberately shifted, or whether this is practice or made-up data. If they are real mistakes, the results above may be affected.
7. **This is patient information.** Keep the file private. Before using the program on real patients, have the doctors and whoever is responsible for such tools at the hospital approve it.

The other files: `train.py` rebuilds the model from `patients.csv`, and `common.py` and `model.joblib` must stay next to `predict.py`.
