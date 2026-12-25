# Chance of being alive six months after arrival

## What I built
A tool that takes a list of new patients and gives each one a percentage chance of being alive 182 days after they came in. It learned from 6,000 earlier patients (2021 to early 2024). About half of them (50%) were alive at six months.

**Use it at the end of day 3 of the stay.** It only uses what is known by then.

## How to use it
Save your new patients as a spreadsheet file (CSV) with the same column names as `patients.csv`, called `new_patients.csv`, in this folder. Someone comfortable with computers then runs:

    python3 predict.py new_patients.csv out.csv

`out.csv` has one number per patient, in the same order. 0.80 means an 80% chance of being alive.

## How good is it?
Tested on patients the tool had not learned from:

- **Ranking: 0.82 out of 1.** If you take one patient who survived and one who did not, the tool gives the survivor the higher chance about 82 times in 100. A coin toss would be 50.
- **Yes or no: about 74 in 100 correct**, if 50% or more is read as "alive". So about 1 in 4 is wrong.
- **The percentages match reality well:**

| Tool said (average) | Actually alive | Patients |
|---|---|---|
| 10% | 11% | 1,135 |
| 30% | 31% | 1,196 |
| 50% | 48% | 1,225 |
| 71% | 71% | 1,300 |
| 88% | 88% | 1,144 |

## What matters most
In order of how much the tool relies on it:

1. **Kidney function** on day 3. Better working kidneys mean a better chance.
2. **Age.** Older patients have a lower chance. In the data, 73% of those under 60 were alive, and 25% of those 85 or older.
3. **Main illness.** Advanced cancer is the worst (32% alive), then liver failure (43%). The other illnesses were between 52% and 59%.
4. **Pulse, blood pressure and fever.** A fast pulse on day 3, lower blood pressure and more days of fever are bad signs.
5. **Breathing.** Fast breathing on day 3, or needing oxygen, is a bad sign.
6. **Nutrition.** A good dietitian score and a good albumin level (a protein in the blood) are good signs.
7. **Other blood tests**, mainly higher lactate and troponin (signs of strain on the body and heart), are bad signs.
8. **Independence before the stay.** Needing help to walk, or having had falls, is a bad sign.
9. **Confusion** on day 3 is a bad sign.

The number of other long-term illnesses, medicines, earlier hospital days, sex and way of arrival added very little once the items above were known.

These are patterns, not proof of cause. Related items share the credit, so treat the order of the lower items as rough.

## Before you use it
- **Some columns are ignored on purpose.** These include where the patient went, the bill, length of stay, palliative care, feeding tube, the last physiotherapy score, nursing hours, antibiotic days, highest lactate, ward moves and the dates. They are filled in later in the stay, or after it. Some even give away the answer ("left to: died"). A test that included most of them scored about 0.89 instead of 0.82, but that score would be false for a patient who is still in hospital.
- **I assumed the dietitian score is taken by day 3.** The column says "first entry" but gives no date. Please check. If it is usually later, leave it empty. Doing without it costs only a little.
- **It is weaker on day 1.** With all day 3 information empty, ranking falls to about 0.74 and yes/no to about 67 in 100. The percentages also tend to be too low (45% on average, when 50% were alive).
- **Empty cells are allowed**, but the more that are empty, the less you should trust the number. The tool gives no warning. Spell illnesses and answers exactly as in `patients.csv`, and use the same units; a misspelled answer is silently ignored.
- **It is only tested on these data.** All patients were very ill, aged 32 to 101, with one of eight main illnesses, and stayed at least 3 days. It may not work for other patients or another hospital. Check it on your own recent patients, and repeat that from time to time.
- **It describes a group, not one person.** "30%" means that of 100 similar patients, about 30 were alive. It does not say which ones.
- **It should not decide care on its own.** It can help start a conversation, but a doctor's judgement comes first. It reflects the care these patients received, including any decisions to limit treatment.
- **This is patient information.** Keep the files private, and ask whoever is responsible for data protection and medical devices at your organisation before using the tool for real patients.
