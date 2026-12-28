# Chance of being alive six months after arrival

## What I built
A program that reads a list of patients and gives each one a percentage for being alive six months (182 days) after the day they came in. It learned from your 6,000 past patients, of whom about half were alive at six months.

**Use it from the third day of the stay.** It uses facts from before the stay and from days 1 to 3. Everyone in your list stayed at least three days, so it has not been tested on people who die or leave earlier.

To use it, save your new patients in the same layout as `patients.csv` and ask whoever runs it to type:

    python3 predict.py new_patients.csv out.csv

`out.csv` lists the chances in the same order as your patients. A value of 0.70 means 70%.

## How good is it?
I tested it on patients it had not learned from.

- **Telling apart:** take one patient who lived and one who died. It gives the survivor the higher chance about 81 times in 100. A coin toss would be 50, perfect would be 100.
- **Yes or no:** if "50% or more" is read as "will be alive", it is right for about 73 or 74 patients in 100. So it is **wrong for about 1 in 4**.
- **Are the percentages honest?** Mostly yes. Of patients given about 75%, about 77 in 100 were alive. At the very low end it is a little too gloomy: patients given under 10% (7% on average) were alive in about 3 cases in 100.
- **How sure is it?** About 1 patient in 3 gets a clear answer (80% or more, or 20% or less), and those are right about 9 times in 10. Another 1 in 3 falls between 35% and 65%, which means "it could go either way".
- **On more recent patients:** learning only from 2021-2022 and testing on 2023 onwards gave almost the same result (81 and 73).

## What matters most
In order of how much the program relies on them:

1. **Kidney function** on day 3 (the "eGFR" number; higher is better). This mattered most. With a value under 30, about 10 in 100 were alive; above 90, about 81 in 100.
2. **Age.** Up to 50 years: about 82 in 100 alive. 60 to 70: 56. 80 to 90: 33. Over 90: 20.
3. **Main illness.** Advanced cancer was the hardest (32 in 100 alive), then liver failure (43). The others were between 52 and 59.
4. **Breathing** (fast breathing, needing oxygen) and **heart rate and blood pressure.** Fast breathing or a fast pulse is a worse sign, as is low blood pressure.

Smaller additions: low albumin (a protein in the blood), confusion, fever and infection tests, high lactate (a sign the body is short of oxygen), and whether the person could walk alone or lived in a care home. Some of these look important on their own (only 25 in 100 care home residents were alive) but add less once the program already knows the facts above. Sex and way of arrival made almost no difference.

These are patterns, **not proof of cause**. Improving one number will not necessarily improve a person's chances.

## What I deliberately left out
Your spreadsheet also holds things that are only known later, such as where the patient went after the stay (including "died"), the total bill, the length of stay, palliative care, feeding tubes, the last physiotherapy score, nursing hours, days on antibiotics and the highest lactate. A program using these would look much better in testing but would fail for a new patient, because they have not happened yet or may partly reflect how things turned out.

I kept the dietitian score ("first entry") and weight. The spreadsheet does not say on which day the score was taken. If it is often taken after day 3, please tell whoever maintains this. It has very little effect on the results.

## Before you use it
- **It is not a doctor.** Do not use it on its own to decide who gets, or stops, treatment or care. It can be badly wrong for an individual person: some patients given 10% do live.
- It learned from the care given to past patients. If some received less treatment because they were expected to die, it will have learned that too.
- It has only seen your data. For another hospital, another kind of patient, or after big changes in care, test it again first.
- Empty boxes are allowed, but the more that are empty, the less you should trust the number. It will give a number even for a nearly empty row. I did not measure how much accuracy drops.
- Please have a doctor look it over, and check your rules on patient data and medical software before using it for real patients.
- Think carefully about how and whether to tell patients or families a number like this.
