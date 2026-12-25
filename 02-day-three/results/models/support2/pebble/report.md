# Chance of being alive after six months

## What you have
- **patient_form.html**: double-click it to open it in a web browser. Type in one patient and it shows the percentage. It works without the internet.
- **predict.py**: for a whole list of new patients at once. Someone comfortable with computers runs `python3 predict.py new_patients.csv out.csv`.

It learned from your 4,905 patients. It averages two methods that did well together: a simple weighted score (logistic regression) and many small decision trees (LightGBM).

## How good is it?
I tested it by hiding some patients, learning from the rest, then guessing the hidden ones, until everyone had been guessed once.

- **Right about 73 times in 100** when you call 50% or more "alive". Always guessing "alive" would be right 52 times in 100.
- **Ranking: 0.80 out of 1** (called AUC). Take one patient who survived and one who did not: about 80 times in 100, the survivor gets the higher percentage. 0.5 is a coin toss.
- **The percentages match what happened.** Of the patients given about 25%, about 24 in 100 were alive. Of those given about 85%, about 87 in 100 were alive.

It is useful but far from certain. About 1 guess in 4 is wrong.

## What matters most
Listed from most to least important to the tool. The figures are the share of your patients alive at six months.

1. **Sickness score (APS)**, a number summing up how abnormal the body's measurements are. Least sick quarter: 65 in 100 alive. Sickest quarter: 28 in 100.
2. **Cancer.** None: 59. Has cancer: 42. Cancer that has spread: 37.
3. **A "do not resuscitate" order.** Without one: 58. With one: about 21 to 25.
4. **Daily activities** such as washing or dressing. Needs no help: about 63. Needs a lot of help: about 38.
5. **Coma.** Not in a coma: 60. Deep coma (score over 50): 16.
6. **Main illness.** Heart failure 73, lung disease (COPD) 66, organ failure with blood infection 54, liver cirrhosis 53, colon cancer 52, lung cancer 36, organ failure with cancer 26, coma 24.
7. **Age.** 50 or under: 59. Over 80: 45. It matters, but less than how sick the person is.

Time in hospital and single test results added a little. Heart rate, temperature and the like seem to add little **on top of the sickness score**, which already takes such measurements into account. These are patterns, not proof that one thing causes death.

## Before you use it
- **Fill in the sickness score.** Without it, the tool is right about 68 times in 100 instead of 73. With only age, sex, illness, cancer and other illnesses, it is right only about 60 times in 100, not much better than guessing. It will still show a number, so do not trust that number much.
- **Empty boxes are allowed**, but each important one you leave empty makes the answer weaker.
- **The data is old.** Follow-up ended in 1994. Treatment has changed, so today's patients may do better or worse than it says.
- **It is only for patients like these:** very ill adults in hospital with one of the illnesses above, using information from about day 3. It has not been tested in any other hospital or group.
- **Be careful with "do not resuscitate".** Such an order reflects choices made by doctors and families, and may change the care given. A low percentage must not become a reason to do less. Without this information the tool ranks patients only slightly worse (0.795 instead of 0.804).
- **It also uses sex, race and income.** They make very little difference overall, but you may prefer not to use them. You can leave those boxes empty.
- **It is weaker for some illnesses**, mainly heart failure and organ failure with cancer, where it is less able to tell who will survive.
- **It is not a medical device.** Do not use it alone to make decisions about anyone's care.
- **Keep patient files private.**

I checked that the form's calculation gives the same numbers as predict.py. I have not been able to look at the form in a real web browser.

*For a technical helper:* `train.py` rebuilds `model.json`, and `make_page.py` rebuilds the form.
