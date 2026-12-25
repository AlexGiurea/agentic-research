# Chance of being alive six months later: what I built and whether to trust it

## Short answer
It is useful as a rough guide, but **do not use it on its own to make decisions about anyone's care**. In tests on patients it had not learned from, its yes/no answer was right about **74 times out of 100**. So about 1 in 4 is wrong.

## What it does
You give it a list of patients as they stand on day 3. It gives each one a number from 0 to 1: the chance of being alive six months (182 days) after arriving. 0.80 means "of 100 patients who look like this, about 80 were alive".

    python3 predict.py new_patients.csv out.csv

The method is a standard, fairly simple one (logistic regression) that adds up the evidence from age, diagnosis, living situation, and measurements and blood tests from the first three days. I also tried several more complicated methods. They did no better.

## How good it is
I used 6,000 patients. About half were alive at six months. Each figure below comes from testing on patients that were held back while the model learned.

- **Telling patients apart:** take one patient who survived and one who died. The model gives the survivor the higher number about 82 times in 100 (a coin toss would be 50; age alone gets 69).
- **Yes/no answers (cut at 0.5):** about 74 in 100 right. It picked out about 73 of every 100 who died and 75 of every 100 who survived.
- **Are the numbers honest?** Largely yes on these patients:

| Model said | Actually alive |
|---|---|
| under 0.10 | 6 in 100 |
| 0.10 to 0.30 | 21 in 100 |
| 0.30 to 0.50 | 40 in 100 |
| 0.50 to 0.70 | 58 in 100 |
| 0.70 to 0.90 | 80 in 100 |
| over 0.90 | 93 in 100 |

- It was somewhat weaker for kidney failure, liver failure and major bleeding (about 71 to 72 right in 100) than for heart failure or advanced cancer (about 76).

## What I deliberately left out
Your file also records things that are only known after day 3: the highest lactate of the whole stay, days on antibiotics, nursing hours, palliative care, feeding tube, the last physiotherapy score, ward moves, the bill, where the patient went, and all the later dates. Using them would make the test scores look better, but you would not have them on day 3. "Where the patient went" even says outright if they died.

## Before you use it
1. **Please check one thing:** is the dietitian's first score usually recorded by day 3? The file does not say. I assumed it is. If it often is not, tell whoever maintains this; removing it changes the results very little.
2. Also check that the number of long-term illnesses is known by day 3, and not only written up after the patient leaves. I assumed it is.
3. **It has only been tested on patients from this one file.** At another hospital, or after treatments or record-keeping change, it may be noticeably worse. Before relying on it, compare its numbers with what really happens to a few hundred new patients.
4. It is for patients still in hospital on day 3. Nobody in the file left or died before then.
5. Blank cells are allowed, but the more that is missing, the less reliable the answer. With 3 in 10 cells blanked at random, it was right about 72 times in 100. A nearly empty row still gets a number, which means very little.
6. It learned what happened under the care these patients received. A low number does **not** mean treatment would be pointless, and it should not be used to withhold care.
7. It cannot see what a doctor sees at the bedside, or what the patient wants.

## Files
`predict.py` (run this), `model.py` and `model.joblib` (the model), `fit.py` (rebuilds the model from `patients.csv`), `claim.json` (what I expect on new patients similar to these: 0.815 for telling patients apart, 0.737 for yes/no answers).
