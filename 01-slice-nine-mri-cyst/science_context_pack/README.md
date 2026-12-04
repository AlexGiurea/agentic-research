# Context pack: "The Slice, Not the Reader"

Read this first. It is the briefing for continuing this research in a new project. Everything here is free of patient identifiers. This is research on a model's behaviour, not a medical read of the patient.

## The question

Can a multimodal LLM, working from a phone photo of an MRI viewer, find that a patient's spine problem includes a cyst and not only herniated discs?

## The case

A 23-year-old man with lumbar radiculopathy was told he had three herniated discs. A second physician, on a neighbouring slice of the same MRI, showed a cyst at L4-5. The radiologist's report (ground truth) lists herniations at L3-4, L4-5 and L5-S1, plus a suspected right paracentral discogenic cyst at L4-5, 17 x 9 mm, pressing on the descending right L5 nerve root. L2-3 is normal.

Two photos existed. Photo 1 shows sagittal T2 slice 10 of 19 plus an axial slice, where only the edge of the cyst is in the slice. Photo 2 shows sagittal slice 9, 5 mm to one side, where the cyst is a clear fluid-bright oval.

## The design

28 independent Claude Fable 5.2 agents, each starting from an empty context with a frozen prompt and one or two photos. Agents wrote their own image-processing code. A rubric (0 to 3) was fixed before launch, a grader agent scored shuffled, coded answers against the report, and every agent's tool calls were audited afterwards for isolation.

- Round one, photo 1: four teams of five (three readers, a skeptic, a chair) under four conditions: no hint, a small hint, a strong hint naming L4-5, and a decoy hint naming the normal L2-3.
- Round two, no hints: three readers with photo 2 only, three with both photos.

## The findings

- Round one: 19 of 20 answers boxed the true lesion. With no level-specific hint, 0 of 6 solo readers ranked a cyst first; they called it a normal epidural vein. With the strong hint, 3 of 3 did. The decoy pulled one reader and the team chair to the wrong level. Team review did not beat solo reading.
- Round two: 6 of 6 unhinted readers ranked a discal cyst first (40 to 55% confidence) and named it the main pain source. 4 of 6 inferred the right side. Readers measured about 7-8 x 14-15 mm.
- Conclusion: detection was robust and characterisation depended on the slice. The model was the same in both rounds, so the limit in round one was the image.

## The caveats that matter

- Photo 2 is the screenshot the second physician took after finding the cyst, with the viewer's reference line crossing it. Round two shows the model can name the lesion on the right slice, not that it would have chosen that slice.
- One patient, one model, three readers per condition: patterns, not statistics.
- The task said "lower-back pain"; the scan was ordered for radiculopathy.
- The rubric did not foresee "probably a vein, cyst possible", so round one has two score columns (grader and strict).
- Agents were isolated by instruction, not sandboxed. The audit of 3,777 tool calls found no breach.
- The patient's written consent to publish the case and image crops is still an open item.

## Natural next steps

1. A slice-selection task: give readers all 19 sagittal images and measure whether they find and prioritise slice 9 unprompted.
2. More cases with physician-marked targets, original DICOM instead of photos, more than one model, and enough readers per condition to estimate rates.
3. Re-run round one with the task wording corrected to radiculopathy.

## What is in this pack

- `The_Slice_Not_the_Reader.pdf`: the full paper (11 pages, numbered references).
- `prompts_and_rubric.md`: the task prompt, the four hint texts and the scoring rubric, verbatim.
- `figures/`: four image crops made by reader agents (the two slices side by side, a blind reader's crop of photo 1, the T2/T1/STIR thumbnail comparison, the measured lesion).
- `results/`: score tables and the blind graders' tables for both rounds, and the four round-one team answers.
- `reader_reports/`: every agent's full report, one file per agent, named by folder id.

## Folder ids to agent names

Round one, no hint: Pip `wc7f128`, Mochi `wb0b36e`, Nori `wb09133`, Flint (skeptic) `w9f38c7`, Sage (chair) `w6cf113`.
Round one, decoy hint: Tofu `w95626b`, Bolt `w78111e`, Juniper `w1e3f0c`, Sable (skeptic) `w4d5183`, Wren (chair) `w3ab39a`.
Round two, photo 2 only: Kiwi `w6e3b34`, Rune `w87e6d5`, Ember `w7b9e1c`.
Round two, both photos: Pesto `w0b946a`, Quill `w23528d`, Maple `w2b31db`.
The remaining files are the small-hint and strong-hint teams and the two graders; each report's first heading gives the role, and its content shows which hint it received.

## Not in this pack, on purpose

The radiology report, the unredacted photos, the answer key and the full redacted photos are held privately by the author.
