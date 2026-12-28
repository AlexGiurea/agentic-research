# 02 · Day Three

**Can you trust a medical model an AI built for you?**

A sealed-exam study by Alexandru Giurea and Claude (Opus 5.6, Anthropic). December 2026. Preprint, not peer reviewed. Not medical advice, and none of these models should be used on patients.

- Website: https://day-three-study.vercel.app
- Paper: [PDF](paper/Can_You_Trust_a_Medical_Model_an_AI_Built_for_You.pdf)

## The question

Someone with no coding skills can now ask an AI for a medical prediction model. A common way for such a model to fail is by using information written down after the moment of prediction. It then looks excellent in its own test and disappoints on a new patient. How often does that happen, and would the user notice?

## The design

- Three people wrote a request in their own words. One of them, the first author, knew the traps.
- Single agents (Opus 5.6, Sonnet 5.6, Haiku 5.5) built 114 models: 54 on SUPPORT2 (survival of very ill adults), 15 on US diabetes readmissions, 45 on a hospital invented for this study so that no AI could remember it.
- Files were raw, raw plus one sentence saying when the prediction is made, or cleaned of late information.
- Every model sat a sealed exam and had to pass five checks fixed in advance. A blind grader read the code and reports.

## The result

- 107 of 114 models passed all five checks.
- Five Haiku models on the raw SUPPORT2 file used "do not resuscitate" orders written after the prediction day. They promised 0.84 to 0.85 and scored 0.75 to 0.77. All five reports said later information had been left out.
- On the invented hospital all 45 passed, so careful behaviour did not depend on memory, and Haiku's failure did not repeat.
- Our automatic report card missed its target: it caught 5 of 7 unsafe models on SUPPORT2 and wrongly flagged 33 of 45 safe ones on the invented hospital.

## A snapshot

This is round one, from December 2026. The paper and website end with five dated predictions that a repeat of the test can prove wrong. The next round keeps the three requests, the five checks and the pass marks, and changes the AIs and the invented hospital.

## Limits

One company's AIs, three requests, at most six models per group, and the operator is itself one of the tested models. Agents could see some of the author's messages. The invented file had a few dates in the future, which may have made agents suspicious. Full list in the paper.

## What is where

- `paper/`: paper source, figures, build script and PDF.
- `showcase/`: the website (`template.html` and `build.py` make `index.html`).
- `results/all_models.csv`: every model's promise, real score and checks. `results/models/`: each model's code, report and claim, without the trained model files.
- `code/`: protocols frozen before each round, scoring scripts, the report card, the invented-hospital generator and the three requests.

SUPPORT2 patient rows are not included. Get the file from https://hbiostat.org/data/. The diabetes file is at https://archive.ics.uci.edu/dataset/296 (CC BY 4.0).
