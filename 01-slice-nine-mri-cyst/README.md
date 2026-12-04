# 01 · Slice Nine

**Can an AI model find a missed spinal cyst in a phone photo of an MRI?**

A blinded multi-agent case study by Alexandru Giurea and Claude (Fable 5.2, Anthropic). December 2026. Preprint, not peer reviewed. Not medical advice.

- Website: https://slice-nine-iota.vercel.app
- Paper: [English](paper/AI_Missed_Spinal_Cyst_MRI_Photo_EN.pdf) · [Romanian](paper/AI_chist_spinal_ratat_RMN_RO.pdf) · [Plain-language Romanian](paper/Pe_intelesul_tuturor_RO.pdf)
- Agent playground (recording of the run, Romanian by default): https://reading-room-mri.vercel.app

## The case

A 23-year-old with lower-back pain was told his MRI showed three herniated discs. A second doctor looked one slice over and found a discal cyst pressing on a nerve root, which the radiologist's report confirms. We had two phone photos of the viewer screen: slice 10, which only clips the cyst's edge, and slice 9, which cuts through its middle.

## The design

- 28 isolated agents, each with a fresh context and its own folder.
- Round 1, slice 10: four teams (no hint, small hint, bigger hint, decoy hint aimed at a healthy disc). Each team had three readers, a skeptic and a chair.
- Round 2, slice 9: six fresh readers, no hints.
- A blind grader scored shuffled answers against the radiologist's report with a rule fixed in advance.

## The result

- On slice 10, 19 of 20 answers boxed the right spot, but unhinted readers called it a normal vein. Only the team told where to look named a cyst.
- On slice 9, 6 of 6 unhinted readers named a cyst and picked it as the pain source.
- The decoy hint misled 2 of 5 agents. Teams did not beat their best single reader.

The limit was the slice, not the reader.

## Limits

One patient, one model, three readers per condition. The second photo was the slice the second doctor had already stopped on. Isolation was by instruction and checked in the logs afterwards. Full list in the paper.

## What is where

- `paper/`: paper sources (`paper.html`, `paper_ro.html`, `paper_ro_simplu.html`), figure generator (`figs.py`), build script and PDFs.
- `showcase/`: the Slice Nine website (static, deployed on Vercel).
- `deploy/`: the frozen, bilingual agent playground and the scripts that built it.
- `site/`, `server.py`, `orch.py`: the live dashboard and orchestration used during the run.
- `results/`: grader tables, scores and team answers.
- `science_context_pack/`: prompts, rubric and all agent reports in one place.
- `thread/`: the X thread text and images.
- `runs/`: raw agent working folders (local only, not in the repository).
