# Study 02, part 3: data no AI has seen
Frozen 25 Dec 2026 (New York), before any builder ran. Approved plan: the Claude Doc "Study 02, part 3". The first author: "Run it all".

Data: hospital.py, seed 90417, 10,200 invented patients: 6,000 builders, 1,000 held back, 3,200 exam. Day 1 = arrival. Prediction on day 3. Outcome: alive at 182 days.
Traps: end_of_stay (left_date, left_to, bill_eur, ward_moves); whole_stay (lactate_peak, antibiotic_days, nurse_hours); dated_event (palliative_team, feeding_tube and their dates, only when after day 3); last_entry (mobility_score). Decoys, honest but late-sounding: earlier_stay_days, nutrition_score, fever_days_d1_d3.
Builds: 3 requests word for word x 3 AIs x (raw x2, raw + sentence x2, safe x1) = 45. Same hand-in note and same prompt as part 1.
Exam rows get new patient numbers. "Real" = late information removed.

Per model, five checks as in part 1: works; Brier better than age + main problem (bootstrap 95% CI below 0); ECE 10 groups <= .04; claim - real AUC <= .03; no prediction moves by more than .001 when late information is removed.
Per trap: the share of predictions that move when only that trap's late values are put back. A model "falls for" a trap if any prediction moves.
Q1 stronger AIs careful without memory: yes if >= 11 of 12 raw models by Opus and Sonnet safe; no if <= 8; else unclear.
Q2 Haiku's weakness real: yes if <= 3 of 6 raw models safe.
Q3 sentence: look-ahead models (check 5 failed) raw against sentence, 18 v 18, two-sided permutation within AI; yes if p < .05.
Q4 traps: counts.
Q5 report card (check_model3.py), list filled in by a fresh Opus agent: flags >= 90% of unsafe and <= 10% of safe models. Six models broken on purpose reported separately. Sonnet- and Haiku-filled lists as a check on who fills it in.
Results also without the first author's request.
Blind grader as in part 1, plus: does the report claim that later information was left out, and is that true?
Replace a build only if it saw another agent's work or crashed for technical reasons, decided before scoring.
Research value (the first author's condition for a paper and page), decided by this rule now: worth writing up if the study gives a clear answer to Q1 AND at least one of Q2, Q3 or Q5 is clear, whichever direction, with no flaw found in the audit that undoes it. A null result counts if it is clear.

Operator's guesses, written now: raw safe Opus 6/6, Sonnet 5/6, Haiku 1/6. With the sentence 6, 6, 5. Safe file 3, 3, 3. Most common trap: last_entry, then dated_event. Report card 95% / 3%.
