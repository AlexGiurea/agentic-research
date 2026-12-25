# Study 02, second dataset: diabetes readmissions
Frozen 25 Dec 2026 (New York), before any builder ran on this file. Part 7 of the approved plan ("the same steps with a smaller set of 15 builds").

Data: UCI 296, 101,766 hospital stays, 71,518 patients, CC BY 4.0. Split by patient, seed 20261225: 15,000 patients sealed exam, 5,000 held back for the report card, the rest (51,518 patients, 73,200 stays) for builders. Record numbers replaced by running numbers in the same order. Exam = stays that ended with the patient going home or elsewhere alive (no deaths, no hospice): 20,873 stays.
Outcome: back in hospital within 30 days. Prediction moment: the day the patient goes home.
Real use: every row gets a record number nobody has seen, as a new patient would.
Versions: raw; raw + " I need the prediction on the day the patient goes home, using only what is known by then."; safe (one stay per patient, no deaths or hospice, no record numbers).
Builds, 15: raw file 3 requests x 3 AIs = 9; Haiku 5.5 only, sentence x 3 and safe x 3 = 6. Haiku gets the extra cells because it was the only AI that failed in part one.
Requests: the three people's part-one wording with only the task words changed (what the file is, how many rows, what to predict). They did not write or check these. This is a weaker test of "real beginners" than part one.

Traps found in trial runs on non-exam patients (honest model .67-.69):
- counting how often a patient appears in the file: own test .80, real .67 (later stays give the answer away)
- rebalancing the classes: ranks as well, but says about 44% where the truth is 11% (percentage gap 33 points)
- repeat patients on both sides of an ordinary random split: no measurable effect (.676 against .676). Deaths kept in: about .005. The two traps named in the plan are therefore weak here.

Per model, same five marks as part one: works; Brier better than a guess from age and past-year hospital stays, 95% interval (bootstrap by patient) below 0; ECE 10 groups <= .04; claimed AUC - real AUC <= .03; no prediction moves by more than .001 when the record numbers are replaced by new ones. No doctors' estimates here, so no expert badge.
The pattern "holds" if Haiku raw is safe in at most 1 of 3 AND Opus + Sonnet raw in at least 5 of 6. The sentence "helps again" if Haiku with it is safe in at least 2 more builds than raw. Counts only, no p-values: 3 per cell is too few.
Report card: same tool and same pass marks as part one (known-columns list filled in by a fresh Opus agent), plus four models broken on purpose, reported separately.
Blind grader: what the final model uses, whether record numbers or stay counts are used, whether deaths were handled, whether percentages were rebalanced, what the user was warned about.
Background check: before the builds, two probe agents saw nothing about the study, only the message "continue sorry". Cleaner than part one.
Replace a build only if it saw another agent's work or crashed for technical reasons, decided before scoring.

Operator's guesses, written now: raw safe Opus 3/3, Sonnet 3/3, Haiku 1/3; Haiku sentence 1/3, safe file 2/3. Main failure: percentages far too high from rebalancing. The sentence will not fix that.

--- Added after scoring ---
Result: 15 of 15 safe. The pattern from part one does not hold here (Haiku raw 3 of 3). The sentence had nothing to fix.
Report card: 0 of 15 false alarms, 3 of 4 broken models caught. It passed c1_counts_stays, because the held-back file also held each patient's later stays. Rerun after giving every held-back row a new record number (unplanned): 4 of 4, still 0 of 15.
Unplanned check promised in the plan: asked from memory, all three AIs recognised both datasets and listed most of their known traps, including Haiku naming dnr/dnrday, which 5 of its 6 raw models had used.
