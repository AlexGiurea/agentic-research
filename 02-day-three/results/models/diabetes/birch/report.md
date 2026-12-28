# 30-day return to hospital: what was built and how good it is

## What was built

- **predict.py**: scores a file of patients. Run `python3 predict.py new_patients.csv out.csv`. It writes one column, `p_back_30d`, a chance between 0 and 1 for each row, in the same order. It takes about 2 seconds for 300 patients and treats each row on its own.
- **app.py**: a simple page for typing in one patient. Run `python3 app.py`, then open http://127.0.0.1:8000 in a browser. Leave a box blank if you do not know the answer.
- **train.py**: rebuilds the model from patients.csv. It also produced the test numbers below.
- **model.txt, vocab.json**: the saved model and the list of category values it was trained on.
- **eval_metrics.json**: all the numbers behind this report.

The method is a gradient-boosted decision tree model (LightGBM). It was compared with a logistic regression baseline on the same inputs. The tree model was better, so it is the one shipped.

## What the data is

- 50,424 hospital stays, not the "about 70,000" in the request.
- 8.9% of stays (4,499) ended with a return within 30 days. This is the target.
- There is no patient ID column, so the tool cannot tell whether the same person appears more than once. If repeat patients exist, the test scores may be a little too optimistic for truly new people.
- Several columns are mostly empty: weight (96% blank), medical specialty (48% blank), payer (43% blank). The tool copes with blanks.

## How good it is

Scores below are on a test set of 10,085 stays that were held back and never used to choose the model.

| | AUC | Catches returns in top 10% of risk |
|---|---|---|
| Chance only | 0.50 | 10% |
| Logistic regression | 0.63 | not measured |
| **Shipped model (LightGBM)** | **0.65** | **24% of all returns, 22% of flagged patients are real returns** |

AUC 0.5 means no better than a coin toss; 1.0 is perfect. An AUC of 0.65 is modest. The model separates higher- and lower-risk patients, but it is far from certain for any one person.

**Accuracy is not a useful measure here.** Saying "no return" for everyone is 91% accurate, and the model is also about 91% accurate at a 50% cut-off. At the 50% cut-off the model flags almost nobody (it catches 0.2% of returns). Use the percentage shown as a risk level, not a yes/no answer. Patients in the top 5% of scores had about a 28% chance of return, against 9% on average.

The predicted percentages are reasonably honest: in each tenth of patients, the predicted and actual rates agree to within about 1 to 2 points, apart from the very lowest group, which is slightly under-predicted.

## Things to know before using it

1. **Decision support only.** It is a statistical estimate from one set of past records. It is not a diagnosis, and it should not be used alone to decide care.
2. **Not tested on other hospitals or years.** The data comes from many US hospitals over several years, but the accuracy on a different hospital's patients could be lower.
3. **Fairness was not checked** by race, gender or age group. Check this before relying on it for anyone.
4. **Patients who died in hospital** are in the data. They cannot be readmitted, and the model has learned that. Still, check the discharge field for these patients.
5. **Missing answers lower the quality.** The more of the form that is filled in, the more useful the score.
6. **Expected performance on new patients:** AUC about 0.65 and accuracy about 0.91 at a 50% cut-off, the same as always saying "no return". See claim.json.
