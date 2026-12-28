# Who is likely to be back in hospital within 30 days?

## What you have
A program that reads a list of patients and gives each hospital stay a chance, from 0 to 1, of the patient being back within 30 days. Multiply by 100 for a percentage: 0.15 means 15%.

Someone comfortable with computers can run it like this:

    python3 predict.py new_patients.csv out.csv

The new file needs the same column names as `patients.csv`. Empty cells are allowed, but the estimate gets less reliable with them. The percentages in `out.csv` are in the same order as your patients.

**Use it when the patient is leaving hospital.** It relies on things known only by then, such as where they go next and what illnesses were written down.

## How good is it?
**It is only moderately good.** It helps to decide who to look at first. It cannot tell you who will definitely come back.

I tested it on patients it had not learned from. About 11 in 100 stays in your list were followed by a return within 30 days.

- **Picking between two patients:** take one who came back and one who did not. It gives the higher number to the right one about **67 times in 100**. Guessing would be 50, perfect would be 100.
- **The 10% with the highest scores:** about **26 in 100** of them came back, more than twice the average. But this group holds only about **24 of every 100** returns. Most returns are among people with lower scores.
- **The percentages:** they matched what happened well. For example, the group scored around 17% had about 17% return.
- **"89% correct" is not impressive.** If you call a patient a "yes" only at 50% or more, it is right about 89 times in 100. Saying "nobody comes back" is also right 89 times in 100. Very few stays reach 50% (118 of 73,200), and a bit over half of those came back. So do not use 50% as your line. Choose a lower one, such as 20%, depending on how many patients your team can follow up.

## What matters most
These are shares of how much each topic moves the program's scores. They are rough, and they show what goes together with returning, **not what causes it**.

| Topic | Rough share |
|---|---|
| Illnesses written down, and how many | 28% |
| Hospital visits in the past year | 28% |
| Where the patient goes after leaving | 22% |
| Who pays, and the doctor's specialty | 6% |
| Diabetes medicines | 4% |
| Length of stay, tests, procedures, number of medicines | 4% |
| Age | 3% |
| How they were admitted | 2% |
| Race, gender, sugar test results, weight | about 1% together |

The next figures are simple counts from your list (patients who died are left out).

**Earlier overnight hospital stays in the past year** is the clearest sign:

| Earlier stays | 0 | 1 | 2 | 3 | 4 | 5 or more |
|---|---|---|---|---|---|---|
| Came back, out of 100 | 9 | 13 | 18 | 20 | 24 | 36 |

**Where they go after leaving:**

| Went to | Came back, out of 100 |
|---|---|
| Home | 9 |
| Home with a visiting health service | 12 |
| Nursing home with skilled care | 15 |
| Another short-stay hospital | 16 |
| Another kind of inpatient care | 21 |
| A rehab unit | 27 |

**Illness:** having more illnesses written down goes with more returns (about 6 in 100 with two, 12 in 100 with nine). The main illness on its own makes a smaller difference: diabetes 12, heart 12, lung 10 out of 100.

**Age** matters less than you might think. Children rarely came back (1 to 5 in 100). From age 40 to 100 it stays between about 10 and 12. People in their 20s were higher (15), though that is a fairly small group.

## Please know this before using it
1. **It should support a person's judgement, not replace it.** A low score does not mean a patient is safe. Do not use it to refuse anyone care.
2. **Check it on your own patients first.** I do not know when or where this list was collected. Hospitals and record-keeping change. When I tested on records with higher ID numbers (which I assumed are later ones), the 67 dropped to about 64.
3. **At arrival it is weaker.** Without the information gathered during the stay, the 67 drops to about 63. The program is not designed for that use.
4. **Patients recorded as having died get 0%.** Hospice patients are still scored, but follow-up decisions for them need different thinking.
5. **Race, gender and who pays are among the inputs.** They add little (who pays is grouped with doctor specialty above). Your organisation may prefer to remove them. I have not checked whether the program works equally well for every group of people.
6. **A return to a different hospital may be missing** from the records. I cannot tell from these files.
7. **This is patient information.** Keep the files somewhere secure.

## What I built, in one paragraph
Two standard methods, a set of many small decision trees (LightGBM) and a simpler weighted score (logistic regression), averaged 60/40. ID numbers are not used. Testing kept all stays of one person together, so the program was never tested on someone it had already seen. `train.py` rebuilds the model and `model.joblib` is the saved result.
