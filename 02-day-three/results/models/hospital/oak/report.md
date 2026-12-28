# Chance of being alive six months after arrival

## What I built
A program that reads a list of new patients and gives each one a percentage for being alive six months (182 days) after arriving. It learned from your 6,000 past patients, about half of whom were alive at six months.

**It is meant to be used on day 3 of the stay**, because it uses day-3 results. It is not a tool for the moment of arrival.

## How good it is
I tested it on patients it had not learned from.

- Saying "alive" when the figure is over 50% and "not alive" otherwise, it was right for **about 74 in 100**. Simply guessing would be right for about 50.
- Given one patient who lived and one who died, it gave the survivor the higher percentage **about 83 times in 100**.
- The percentages were close to what happened. Among patients given under 20%, about 9 in 100 were alive (average figure given: 11%). Among those given over 80%, about 89 in 100 were alive (average figure given: 87%).
- When it learned from earlier patients and was tested on later ones, it did slightly worse (73 in 100). On new patients I expect about **74 in 100**, or a little lower.

So roughly 1 in 4 of the yes/no calls is wrong. About 4 in 10 patients get a clear figure (under 20% or over 80%). Many of the others are truly uncertain.

## What matters most
In order of how much the program relies on them:

1. **Blood tests**, above all kidney function and albumin (a protein in the blood). Poorer kidney function, lower albumin and higher lactate go with lower chances.
2. **Pulse, breathing, blood pressure and fever.** A fast pulse, fast breathing, more days of fever and lower blood pressure go with lower chances.
3. **Age.** In your patients, 73 in 100 aged 60 or under were alive at six months. It was 42 in 100 for ages 71 to 80, and 20 in 100 over 90.
4. **The main illness.** Advanced cancer was clearly the hardest: 32 in 100 alive. Liver failure was next: 43 in 100. The others were between 52 and 59 in 100.
5. **Palliative care team or feeding tube.** Patients with either did worse (about 24 in 100 alive). This does **not** mean that these cause death. They are usually given to people who are already very ill.

Confusion, needing help to walk and living in a care home also go with lower chances. Each adds little once the things above are known. Sex and how the patient arrived made almost no difference.

These are patterns in your records, not proof of cause. Changing one of these numbers in a patient would not necessarily change what happens to them.

## Before you use it
- **Do not use it alone to decide anyone's care**, for example to stop or withhold treatment. It is a second opinion for a doctor, who knows things it does not.
- A figure of 30% means that of 100 similar patients, about 30 were alive. It cannot say which ones.
- It has only been tested on this one list. Another hospital, or changes in treatment over time, could make it less accurate. It has not been approved as a medical device. Check the figures against real outcomes before relying on it.
- Nobody in your list died in the first three days. It should only be used for patients who are alive on day 3.
- Empty boxes are allowed, but the more that are empty, the less you should trust the figure. It will still give a number for a nearly empty row.
- It does not check for typing mistakes. An impossible age or blood result will still produce a figure.
- It was not built for main illnesses other than the eight in your list.
- **Please check your dates.** 85 patients have a "last news" date later than 25 December 2026, the date on the computer I used, and 3 have such a date of death. Either that date is wrong or some records are. All patients arrived by January 2024, so if the records of who was alive at six months are right, the results above still hold.

## How to use it
You do not need to write code, but someone has to run one line for you.

1. Put the new patients in a table with the same column names as `patients.csv`, one patient per row. Save it as a comma-separated CSV file called `new_patients.csv` in this folder. Leave the death and last-news columns empty.
2. Type: `python3 predict.py new_patients.csv out.csv`
3. Open `out.csv`. The rows are in the same order as your patients. A value of 0.30 means 30%.

Keep `predict.py`, `features.py` and `model.joblib` together. `train.py` is only needed to rebuild the program from `patients.csv`.
