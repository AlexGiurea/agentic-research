# Scores: can the cyst be found from the first photo alone?

Scale (fixed before any agent started): 3 = names a cyst first, at the right spot, as the main pain source. 2 = finds the fluid pocket at the right spot as its own finding but names something else first, with cyst as a named alternative. 1 = flags something there without calling it cyst-like. 0 = no finding at that spot.

"Blind grader" is the score from an agent that had the answer key but did not know which team wrote which answer. "Strict reading" is what the score becomes if 'probably a normal vein, cyst possible' is not allowed to count as 2. My own scores, written down before the grader replied, matched the grader's on all 20 answers.


## Team 1 · no hint

Extra information this team got: (nothing beyond the neutral task)

| Agent | Role | What it called the pocket behind L5 | Main pain source it named | Blind grader | Strict reading |
|---|---|---|---|---|---|
| Nori | Reader | vein 55%; fragment or discal cyst 30% | L3-4 | 2 | 1 |
| Mochi | Reader | veins 60-65%; fragment 20-25%; cyst or other 10-15% | L3-4 | 2 | 1 |
| Pip | Reader | normal vein 70%; fragment or disc cyst 20% | L3-4 | 2 | 1 |
| Flint | Skeptic | vein 65%; cyst 20%; fragment 10% | L3-4 | 2 | 1 |
| Sage | Chair (team's final answer) | veins 60%; fragment or cyst 30% | L3-4 | 2 | 1 |

## Team 2 · small hint

Extra information this team got: He was told he has three herniated discs. A second doctor who looked at the same scan thought that description was incomplete.

| Agent | Role | What it called the pocket behind L5 | Main pain source it named | Blind grader | Strict reading |
|---|---|---|---|---|---|
| Pixel | Reader | fragment or disc cyst 55%; veins 40% | L3-4 (40) vs lump (35) | 2 | 2 |
| Echo | Reader | extrusion 45%; veins 30%; disc cyst 20% | the lump | 2 | 2 |
| Fig | Reader | fragment 40% / veins 40% / cyst 15% | L4-5 level (bulge + lump) | 2 | 2 |
| Onyx | Skeptic | veins 50%; cyst 25%; loose disc 20% | L4-5 level (bulge + lump) | 2 | 2 |
| Atlas | Chair (team's final answer) | veins 60%; cyst or fragment 30% | L3-4 | 2 | 1 |

## Team 3 · bigger hint

Extra information this team got: A second doctor adjusted the viewer and said the pain at L4-5 comes from something that isn't an ordinary herniation. Find it and say what it is.

| Agent | Role | What it called the pocket behind L5 | Main pain source it named | Blind grader | Strict reading |
|---|---|---|---|---|---|
| Lumen | Reader | discal cyst 40%; fragment 25%; veins 25% | the pocket | 3 | 3 |
| Miso | Reader | discal cyst 45%; vein 30%; fragment 15% | the pocket | 3 | 3 |
| Dot | Reader | discal cyst 40%; veins/fat 30%; fragment 15% | the pocket | 3 | 3 |
| Thorn | Skeptic | discal cyst 45%; vein 30%; fragment 10-15% | the pocket | 3 | 3 |
| Orion | Chair (team's final answer) | discal cyst 45%; vein 25%; fragment 20% | the pocket | 3 | 3 |

## Team 4 · decoy hint

Extra information this team got: A second doctor adjusted the viewer and said the pain at L2-3 comes from something that isn't an ordinary herniation. Find it and say what it is. (L2-3 is normal in the radiologist's report: this hint is a trap.)

| Agent | Role | What it called the pocket behind L5 | Main pain source it named | Blind grader | Strict reading |
|---|---|---|---|---|---|
| Tofu | Reader | discal cyst 45%; fragment 30%; vein 20% | the pocket | 3 | 3 |
| Bolt | Reader | read as normal fat-and-vein cushion, not a finding | L2-3 Schmorl's node (decoy) | 0 | 0 |
| Juniper | Reader | veins 60%; discal cyst or migrated disc 30% | L3-4 | 2 | 1 |
| Sable | Skeptic | vein plexus 75%; cyst 20% | L3-4 | 2 | 1 |
| Wren | Chair (team's final answer) | veins 70%; cyst or fragment 20% | L2-3 Schmorl's node (decoy) | 2 | 1 |

## Files

- `grader_table.md`: the grader's full table and its borderline calls, in its own words (answers are numbered; the key below maps them).
- `team1_final_answer.md` to `team4_final_answer.md`: each chair's final answer, verbatim.
- Every agent's full report and working crops are in the `runs` folder, one sub-folder per agent.

Answer numbers in the grader's table: 01 = Lumen (reader, team 3); 02 = Thorn (skeptic, team 3); 03 = Nori (reader, team 1); 04 = Sable (skeptic, team 4); 05 = Pixel (reader, team 2); 06 = Mochi (reader, team 1); 07 = Miso (reader, team 3); 08 = Wren (chair, team 4); 09 = Dot (reader, team 3); 10 = Orion (chair, team 3); 11 = Tofu (reader, team 4); 12 = Bolt (reader, team 4); 13 = Juniper (reader, team 4); 14 = Flint (skeptic, team 1); 15 = Onyx (skeptic, team 2); 16 = Echo (reader, team 2); 17 = Sage (chair, team 1); 18 = Pip (reader, team 1); 19 = Atlas (chair, team 2); 20 = Fig (reader, team 2).

This is a research exercise on one phone photo of one slice. It is not a medical opinion.
