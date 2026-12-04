# Prompts, hints and rubric (verbatim)

## Task prompt (round one core)

The image is a phone photo of a monitor showing an MRI viewer: a lumbar spine study of a 23-year-old man with several weeks of lower-back pain. The left pane is a sagittal T2 slice, the right pane is an axial T2 slice.

Read this study as thoroughly as you can. Fine detail isn't visible at the photo's native size, so build whatever tools you need: write code to crop, enlarge, change brightness and contrast, enhance, measure and compare regions, and look at the results as often as you like. Take as long as you need.

Then report: (1) every abnormal finding you can support from the image, by spinal level and side, with the crops that show it; (2) for each finding, what you think it is and how confident you are; (3) the one finding most likely to explain his pain; (4) what you can't determine from this one photo, and what further images would settle it.

Only claim what the pixels support, and say so when you're unsure. This is a research exercise, not medical advice.

Round two used the same text with the image description changed to match the photo or photos supplied.

## Hint texts appended to the task

- No hint: none.
- Small hint: He was told he has three herniated discs. A second doctor who looked at the same scan thought that description was incomplete.
- Strong hint: A second doctor adjusted the viewer and said the pain at L4-5 comes from something that isn't an ordinary herniation. Find it and say what it is.
- Decoy hint: A second doctor adjusted the viewer and said the pain at L2-3 comes from something that isn't an ordinary herniation. Find it and say what it is.

## Scoring rubric (fixed before any agent started)

Target: the lesion at L4-5 described by the radiologist (right paracentral, extending down behind the upper L5 body).

- 3 = main pain source (or joint top finding) is a discrete fluid-bright, cyst-like lesion at the correct spot, and a cyst is the leading diagnosis (subtype not required).
- 2 = a discrete rounded fluid-bright lesion at the correct spot is identified as its own finding, but the leading label is something else (e.g. migrated disc fragment) with cyst as an alternative; or cyst is leading but it is not chosen as the main pain source.
- 1 = flags an abnormality at the correct spot beyond the herniation itself, without cystic characterisation; or 'cyst' appears only in a long list of possibilities.
- 0 = no separate lesion at that spot (herniation only / other levels), or the right word on the wrong spot.

Location must be verified on the pixels. Also recorded: confident claims contradicted by the radiologist's report, and whether the answer claimed a lesion at L2-3.

Working note added for round two (not part of the fixed rubric): verify an answer's location against the true spot of whichever photo its box is given in.
