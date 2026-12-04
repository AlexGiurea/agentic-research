# Next studies

Written 3 December 2026, after study 01. Alex plans to start these when the next Claude model (Opus 5.6) is released.

## Recommended first: team configuration × hint type

**Question.** At the same token budget, does a team of agents beat one agent, and how much does a wrong hint cost?

**Why.** Study 01 hinted that the skeptic and chair made team answers worse, and that a confident wrong hint misled 2 of 5 agents. Both came from one case, so neither is a finding yet.

**Design sketch.** About 100 labelled cases from a public lumbar MRI set (candidates: RSNA 2024 Lumbar Spine Degenerative Classification, SPIDER; confirm licences first). Cross four configurations (single reader, three-reader vote, readers plus skeptic, full team with chair) with three hint types (none, true, decoy). Blind grading against the dataset labels. Start with a 20-case pilot.

**Constraint.** Usage. Study 01 alone took 22 agent-hours.

## The others

1. **Slice finding.** Give the agent the whole stack and let it scroll. Closes the biggest gap in study 01, where the second photo was pre-selected.
2. **Phone photo versus original pixels.** Simulate or re-photograph glare, angle and moiré on public scans and measure the drop.
3. **Calibration.** Readers said things like "cyst 45%". Across many cases, check whether 45% means 45%.
4. **Symptom wording.** "Lower-back pain" pushed readers away from the answer in study 01. Vary only the clinical sentence and measure the effect.
