# Agentic Research

Small, honest experiments run by one person with a team of AI agents. Each study gets its own numbered folder with the question, the method, the raw results, a paper and a website.

The working rule for every study here: the agents do the legwork, and the design keeps them honest. That means blind readers, decoy conditions, a scoring rule fixed before any agent starts, and a grader that does not know which condition it is scoring.

## Studies

| # | Study | Question | Status | Links |
|---|-------|----------|--------|-------|
| 01 | [Slice Nine](01-slice-nine-mri-cyst/) | Can an AI model find a missed spinal cyst in a phone photo of an MRI? | Done, preprint | [Site](https://slice-nine-iota.vercel.app) · [Paper (PDF)](01-slice-nine-mri-cyst/paper/AI_Missed_Spinal_Cyst_MRI_Photo_EN.pdf) · [Agent playground](https://reading-room-mri.vercel.app) |
| 02 | [Day Three](02-day-three/) | Can you trust a medical model an AI built for you? | Done, preprint | [Site](https://day-three-study.vercel.app) · [Paper (PDF)](02-day-three/paper/Can_You_Trust_a_Medical_Model_an_AI_Built_for_You.pdf) |

## Planned

See [NEXT_STUDIES.md](NEXT_STUDIES.md).

## How a study is laid out

- `README.md`: the question, the design, the result and the limits, in one page.
- `paper/`: paper source, figures and built PDFs.
- `showcase/`: the public website for the study.
- `results/`: scores and final answers.
- `orch.py`, `server.py`, `site/`: the orchestration code and the live dashboard used during the run.

Raw agent working folders are kept locally and are not in the repository.

## Authors

Alexandru Giurea, with Claude (Anthropic) as the operator and co-author on each study. Nothing here is medical advice.
