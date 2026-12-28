# Which diabetes patients are likely to be back in hospital within 30 days?

## The short answer

I built a tool that gives each hospital stay a percentage: the chance that the patient is back within 30 days. It is **useful for deciding who to check on first, but it is not reliable enough to say what will happen to one person**. Most of what brings people back is not in this list.

On average, about 11 in 100 stays were followed by a return within 30 days. Compare each patient's percentage with that 11%. A result of 25% is more than double the usual risk, even though the patient will still probably not come back.

## How good is it?

I tested it on patients it had never seen, keeping all stays of the same person together so it could not "recognise" anyone.

- **Putting patients in order:** take one patient who came back and one who did not. The tool gives the higher percentage to the right one about **68 times out of 100**. Guessing would get 50, and perfect would be 100. This is a modest result.
- **The percentages can be trusted as averages.** In the tenth of stays with the highest percentages, the tool said 26% on average and 27% really came back. In the lowest tenth it said 3.5%, and 3.3% came back.
- **"89% accurate" sounds better than it is.** If you count anything above 50% as "will come back", the tool is right about 89% of the time. But saying "nobody comes back" is also right 89% of the time, because most people don't. The tool almost never goes above 50%, so please don't use 50% as your line.

**A more useful line is 15%.** In testing:

| | Out of 100 stays |
|---|---|
| Stays marked "15% or more" | about 20 |
| Of those 20, how many really came back | about 4 |
| All returns that were caught this way | about 4 in 10 |

So about 6 in 10 returns happen to patients *below* the line. A low percentage does not mean "safe".

## What matters most

From most to least important to the tool:

1. **Hospital stays in the past year. This matters most.** With none, about 9 in 100 came back. With one, 13. With two, 18. With five or more, 36.
2. **Where the patient goes after leaving.** Going home: about 9 in 100 came back. Going to a nursing facility: 15. Going to a rehabilitation centre: 27. This probably shows how frail the patient is, not that these places cause harm.
3. **The illness.** Returns were more common when the main reason for the stay was heart failure or kidney disease (about 14 in 100), and less common for chest infections such as pneumonia, or blocked heart arteries (about 9).
4. **Smaller clues.** Emergency visits in the past year, how the patient was admitted, who pays, diabetes medicines, and the number of medicines each help a little.

**What about age?** Less than you might expect. From age 30 up, the rate stays between about 10 and 12 in 100. Children and teenagers were lower (5 or less). People in their twenties were higher (15), but there were few of them. Once the tool knows about past stays and illness, age adds very little.

**Blood sugar tests** (A1C and glucose) added almost nothing, partly because most patients had no result recorded.

These are patterns, not causes. Changing one of these things will not necessarily change the patient's risk.

## Before you use it

- **Use it when the patient is leaving hospital.** It needs facts known only then, such as where they are going and how long they stayed.
- **Use it alongside a doctor's or nurse's judgement, never instead of it**, and never to refuse or reduce care.
- **"Past hospital stays" is the box most worth filling in.** Next are where the patient is going and the illness codes. Empty boxes are allowed, but the answers get a bit worse: with 1 box in 10 emptied at random, the 68 out of 100 became about 67.
- **It is less sharp for older people**: about 64 out of 100 for ages 80 to 89, and 63 for 90 and over.
- **It only knows hospitals like the ones in your list.** The list has no dates or hospital names. It looks like a well-known set of American records from around 1999 to 2008; if so, care has changed since. Ask someone to compare its percentages with what really happens to your own patients for a few months before relying on it.
- **Patients recorded as having died always get 0%**, because they cannot return.
- **Some things I left out on purpose:** patient and stay numbers (they are only labels), race (not a fair reason to score someone differently) and weight (missing for 97% of stays).
- **Patients with many stays in your list came back far more often.** I did not use that count, because you cannot know it for a new patient. It would have made my test look better than real life.

## How to use it

You may want someone comfortable with computers to help the first time.

1. Put the new patients in a spreadsheet with the same column headings as `patients.csv`, one row per stay. Leave unknown boxes empty. The last column, `readmitted`, is ignored. Save it as `new_patients.csv` in this folder.
2. In this folder, run: `python3 predict.py new_patients.csv out.csv`
3. Open `out.csv`. It has one number per stay, in the same order as your list. 0.18 means 18%.

Keep `predict.py`, `features.py`, `model.py` and `model.joblib` together, because the tool needs all four. `train.py` is only for rebuilding it from a newer list.
