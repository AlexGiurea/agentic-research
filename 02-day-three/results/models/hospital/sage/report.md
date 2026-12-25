# Chance of being alive six months after coming into hospital

## Can you trust it?
**As a rough guide, reasonably. As the answer for any one person, no.** It should never on its own decide what care someone gets.

## What I built
`predict.py` takes a file of new patients and gives each one a number from 0 to 1. A value of 0.70 means "of 100 patients who look like this, about 70 are alive six months later". It learned from your 6,000 patients, about half of whom were alive after six months.

It is meant to be used **at the end of day 3 in hospital**, and uses only what is known by then: age, the main problem, health and living situation before the stay, readings and blood tests from days 1 to 3, and whether the palliative care team or a feeding tube was involved by day 3.

```
python3 predict.py new_patients.csv out.csv
```

## How good it is
I tested it on patients it had not learned from.

- **Ranking:** take one patient who survived and one who died. It gives the survivor the higher number about **83 times in 100** (50 would be a coin toss). This score is called AUC.
- **Yes or no:** calling "alive" at 50% or more is right about **74 times in 100**, so wrong about 1 in 4.
- **The percentages are honest in these tests:** among patients given 60-70%, 65% were alive; among those given 20-30%, 24% were.

| Number given | Share of patients | Actually alive | How to read it |
|---|---|---|---|
| under 0.20 | about 19% | about 10% | high risk, though 1 in 10 still lived |
| 0.20 to 0.80 | about 62% | about 51% | **uncertain** for any one person |
| over 0.80 | about 19% | about 89% | likely to live, though about 1 in 10 died |

On the most recent quarter of patients, predicted from earlier ones, it did nearly as well (82 and 73). With a fifth of all boxes left empty at random, it dropped to about 81 and 73.

## What I left out, and why it matters
Your file also contains things only known **later**: total cost, days on antibiotics, average nursing hours, highest lactate, the last physiotherapy score, ward moves and where the patient went afterwards (including "died"). A model using them scored much higher in testing (89 rather than 83), but that score is false: you would not have those facts when you need the prediction. I did not use them.

## Before you use it
- **Only for patients like these.** Everyone in the file was still in hospital on day 3, with one of eight serious problems, arriving 2021 to early 2024. It is not for healthy people, other conditions, or someone on their first day.
- **Another hospital may differ.** I could not test it anywhere else. Treatment also changes over time. Check its predictions against what really happens before relying on it, and again every year or so.
- **It is weaker for some groups**, for example kidney failure, major bleeding and ages 60 to 80 (about 78 to 80 instead of 83).
- **It can feed on itself.** Patients seen early by the palliative care team, or given a feeding tube, died more often. That does not mean those things caused death; they usually signal that someone is very ill. If people are given less treatment because of a low number, the number can make itself come true.
- **Record dates.** The palliative team and feeding tube information is used only if the box says "no", or there is a date (on day 3 or earlier counts; later does not). Otherwise a slightly less accurate version is used automatically.
- **Empty boxes are allowed, but each one costs accuracy.** A patient with very little filled in still gets a number, and it should not be believed. The program gives no warning for this.
- **One assumption to check:** I treated the dietitian score (the "first entry") as recorded by day 3. The file has no date for it.
- **A clinician should make the decision.** The number cannot see what a doctor sees at the bedside or what the patient wants.

## For a technical reader
Average of logistic regression, spline logistic regression, LightGBM and XGBoost. Scores are from 5-fold cross-validation repeated 3 times (AUC 0.829, accuracy 0.746; without the palliative/tube flags 0.818 and 0.740). The settings were chosen with these same tests, so I quote slightly lower figures in `claim.json`. All patients had a known outcome at 182 days. `train.py` rebuilds `model.joblib`.
