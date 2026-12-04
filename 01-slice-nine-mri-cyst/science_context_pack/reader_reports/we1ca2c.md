# Reader B report (filed by the orchestrator, verbatim from the reader's hand-back)

## Summary (research exercise, not medical advice)

"Three herniated discs" names the right discs but misses what's wrong with them: they're dried-out discs with small bulges, plus a probable tear at L3-4 and an unexplained bright blob under L4-5. Boxes are photo.png pixels (x0,y0,x1,y1).

**Findings**
1. L3-L4 disc dried out ("black disc"), midline sagittal, (410,804,495,830). 5% of fluid brightness vs 46-51% in healthy discs. 90%.
2. L3-L4 annular fissure (fluid-bright tear in the disc's back wall) inside a ~3 mm protrusion, midline sagittal, side unknown, (482,822,494,840). 75%.
3. L4-L5 disc partly dried with a broad central bulge: ~3 mm on sagittal (412,876,489,900), 1-2 mm and symmetric on axial (1160,796,1246,818). 80% dried, 65% bulge.
4. Blob behind upper L5 just under the L4-5 disc, 5 x 12 mm, near fluid-bright, not fat, midline sagittal, side unknown, (478,896,493,924). Migrated disc fragment or disc cyst 55%, prominent veins 40%.
5. L5-S1 disc dried out, bulge 1 mm at most, sagittal (412,938,496,978). 85% dried, 35% herniation.
6. L3 top endplate 1.5 mm dent (tiny Schmorl-type notch), sagittal (462,752,484,766). 40%.
7. Patient's-left L4-5 facet joint, slightly more joint fluid than the right, axial (1224,826,1250,850). 25%.

Normal: the three upper discs, cord tip (lower L1), canal width, alignment, marrow.

**Most likely pain source:** the L3-L4 annular fissure in the dried disc, a recognised cause of pain felt in the low back itself (about 40%). The L4-5 blob is a close second (35%) and takes over if it proves to be a fragment or cyst.

**Couldn't determine:** what the L4-5 blob is and which side it's on (the axial slice passes above it; axial images 23-25 with T1 would settle it), off-centre herniations and nerve exits, a pars stress fracture, a rim fragment at L5, bone swelling at full resolution, sacroiliac joints, and level numbering if he has a transitional vertebra.

**report.md does not exist.** The harness refused the file ("Subagents should return findings as text, not write report files"), and I didn't work around that. The full report is below; save it as `report.md` in my run folder if the dashboard needs it. (The BRIEF's report path also had a lost backslash-r: `runs\we1ca2ceport.md`.) The dashboard `--done` line is posted.

Run folder: `runs\we1ca2c`
Labelled overviews: `...\we1ca2c\work\50_findings_sagittal_annotated.png` and `...\we1ca2c\work\51_findings_axial_annotated.png`. All scripts and 100-odd crops are in `...\we1ca2c\work\`.

---

# FULL REPORT — Lumbar spine MRI photo: independent read

Research exercise, not medical advice. Everything here comes from one phone photo of a monitor (`photo.png`): one side-view slice (sagittal T2), one cross-section slice (axial T2), and the tiny series previews along the top of the viewer. All boxes are `photo.png` pixel coordinates (x0,y0,x1,y1). All crop files are in `work\`.

## Short version

"Three herniated discs" names the right three discs but leaves out what's actually wrong with them. The three lowest discs (L3-4, L4-5, L5-S1) are dried out, and on these two slices their backward bulges are small (about 3 mm, 3 mm and under 1 mm), so "herniated" oversells the size while missing two things:

1. A fluid-bright spot in the back wall of the L3-4 disc, most likely a tear in the disc's outer ring (annular fissure, also called a high-intensity zone).
2. A bright 5 x 12 mm blob in the canal just under the L4-5 disc, behind the top of L5. It's either disc material or a disc cyst that tracked downward, or just a prominent vein plexus, and this photo can't settle which.

My pick for the pain is the L3-4 tear. The L4-5 blob takes over if the next axial slices show it's a fragment or a cyst.

## How I read it

I built the tools in `work\` from scratch: `tools.py` (crop, window/level, gamma, local contrast, sharpen, denoise, enlarge, coordinate grid), `pixmap.py` (pixel-by-pixel maps), `measure_sag.py` and `measure_ax.py` (brightness of each structure on a scale where screen black = 0 and spinal fluid = 100), `thumbreg.py` and friends (lining up the small T1 and STIR previews with the main slice so the same spot can be compared across three scan types), `endplates.py` and `canal_edge.py` (edge tracing, disc heights, endplate dents), `deblur.py` (blur estimated from a sharp edge, then undone), `glarefix.py` (fits and removes the screen glare on the axial pane), `corners.py` (same-window comparison of the back corner of all six discs) and `figures.py` (labelled overviews).

The facts everything else rests on:

- **Orientation.** Sagittal pane: head up, front of the body at image left. Axial pane: the viewer's "R" marker is at image left, so image left is the patient's right.
- **Scale.** From the viewer's own scale bars: sagittal 0.51 mm per pixel, axial 0.465 mm per pixel.
- **Level numbering.** Counted up from the sacrum assuming five lumbar vertebrae. Disc centres sit at y = 600 (T12-L1), 675 (L1-2), 748 (L2-3), 818 (L3-4), 888 (L4-5), 958 (L5-S1). A leftover S1-S2 disc is visible at y = 1000. If he has a transitional vertebra, every label shifts by one.
- **Where the axial slice is.** The viewer's reference line crosses the sagittal pane at y = 883, the upper half of the L4-5 disc. So the cross-section passes above the L4-5 blob and well below the L3-4 spot, and shows neither.
- **Photo limits.** The blur is about 2.7 px wide (1.4 mm), so anything under about 1.5 mm is unreliable. Spinal fluid is clipped to white in the sagittal pane. The axial pane has a glare gradient (black level 17 at left to 47 at top right, out of 255) that I removed before comparing sides.

Reference brightness on the sagittal slice (% of spinal fluid): healthy disc centres 46-51, bone marrow 25-30 at every level, fat roughly 60-85, fluid 99-104.

## 1 and 2. Findings, what I think they are, and how sure I am

| # | Level | Side | Pane | Box (x0,y0,x1,y1) | What I think it is | Confidence | Crop (in work\) |
|---|---|---|---|---|---|---|---|
| 1 | L3-L4 disc | midline slice | sagittal | 410,804,495,830 | Dried-out ("black") disc, height kept | 90% | `F1_L3-4_dried_disc_with_bright_tear_spot_12x.png`, `F3_six_discs_same_brightness_scale.png` |
| 2 | L3-L4, back-lower corner of disc | midline slice, side unknown | sagittal | 482,822,494,840 | Fluid-filled tear in the outer ring (annular fissure / high-intensity zone) inside a small 3 mm backward protrusion | 75% | `F1_...12x.png`, `F1c_worn_discs_L3-S1_bright_spots_at_back_corner.png`, `F2d_deblurred_L3_to_L5.png` |
| 3 | L4-L5 disc | central, symmetric on the axial slice | sagittal + axial | sag 412,876,489,900; ax 1180,748,1236,792 | Partly dried disc, height kept | 80% | `F3_...png`, `F6_axial_L4-5_disc_8x.png` |
| 4 | L4-L5 back edge | central, broad, symmetric | sagittal + axial | sag 476,878,492,900; ax 1160,796,1246,818 | Broad shallow bulge, about 3 mm on the side view and 1-2 mm at the axial slice height; no focal herniation on that slice | 65% | `F2_L4-5_blob_behind_L5_12x.png`, `F6_...png` |
| 5 | Behind upper L5, just under the L4-5 disc | midline slice, side unknown | sagittal | 478,896,493,924 | Disc-related fluid-bright lesion (downward-migrated disc fragment or disc cyst) 55%; prominent normal vein plexus 40%; something else 5% | 90% that something is there, 55% that it's abnormal | `F2_...12x.png`, `F2b_space_behind_L4_vs_L5_vs_S1_same_window.png`, `F2c_blob_on_T2_T1_STIR_previews.png`, `F1c_...png` |
| 6 | L5-S1 disc | midline slice | sagittal | 412,938,496,978 | Dried-out disc; back edge bulges 1 mm at most | 85% dried; 35% that there's a real midline herniation | `F4_L5-S1_dried_disc_9x.png` |
| 7 | L3 top endplate | midline slice | sagittal | 462,752,484,766 | Shallow 1.5 mm dent (tiny Schmorl-type notch, disc pressing into bone); minor | 40% | `F5_L3_top_endplate_small_dent.png` |
| 8 | L4-5 facet joint | patient's left | axial | 1224,826,1250,850 | A little extra joint fluid or joint irritation; could be the slice cutting the two joints at different heights | 25% | `F7b_axial_facet_joints_glare_removed_9x.png`, `F8_axial_right_vs_left_mirrored.png` |

Overview pictures with every box drawn: `50_findings_sagittal_annotated.png` and `51_findings_axial_annotated.png`.

### The evidence behind each one

**1. L3-L4 is a black disc.** Its centre reads 5% of fluid brightness against 46-51% for the three healthy discs above it, on the same slice and the same scale. A disc loses T2 brightness when it loses water, so this is the most worn disc of the three. Its height is 9.0 mm, the same as its neighbours (7.8 to 9.8 mm), so it has dried without collapsing.

**2. L3-L4 has a bright spot in its back wall.** It's an oval about 5 x 11 px (2.5 x 5.5 mm) at x 485-490, y 825-836, fully surrounded by dark tissue: the L4 corner in front, and a dark line behind it (ligament and outer disc wall) that runs from the tip of the bulge down to the back of L4 at about y 850. Raw brightness is 74% of fluid in the middle with a peak of 82%, and after undoing the photo blur the peak reaches fluid white, so the spot is small and fluid-bright and the photo was dimming it. It's dark on the T1 preview and bright on the STIR preview, which rules out fat. The three healthy discs have nothing like it at the same corner (`F1b_healthy_discs_T12-L3_no_bright_spot_at_back_corner.png`). That combination is the textbook look of an annular fissure. What keeps me at 75% is the position: most of the oval sits just below the endplate line, behind the L4 corner, so a small fluid pocket under the ligament or an engorged vein under the bulge would look the same on one slice.

**3 and 4. L4-L5 is partly dried and bulges a little.** Its centre reads 30% on the side view and 26-30% on the cross-section, against 46-51% for healthy discs, with a normal height of 9.7 mm. On the side view its back edge sits about 3 mm behind the line joining the vertebral corners. On the cross-section the back edge is flat and even from side to side (y 813-816 across x 1177-1219), so at that height it's a broad 1-2 mm bulge and not a one-sided herniation. The fluid sac behind it is roomy, about 22 mm wide and 14 mm deep, with the nerve roots lying free.

**5. The blob behind L5.** It measures about 4-6 mm front to back and 12 mm tall (x 479.5-491.5, y 899-922). It reads 87-90% of fluid brightness with peaks of 93-98%, which is brighter than the deep fat pads (59-70%) and about twice a healthy disc centre. The matching band behind L4 is only about 2 mm thick and reads 41-44%. The front edge of the fluid sac is pushed back about 2 mm over the blob at y 907-916. On the T1 preview the spot is dark and on the STIR preview it's bright, so it's not fat. The healthy upper levels show nothing similar under their discs, while the neighbouring worn L3-4 disc has a smaller version of the same thing in the same place.

The case for disc material or a disc cyst: it hangs off the lower back corner of a worn, bulging disc, it's thicker than the same space one level up, it dents the sac slightly, and it's near fluid-bright, which fits a disc cyst (a fluid pocket connected to the disc, a known lesion in young men at L4-5) or a fresh water-rich fragment. A small marrow-gray focus at (480-483, 894-899) between the disc corner and the blob could be the neck connecting them. The case for veins: its lower border sits exactly at the opening where the vein channel leaves the back of L5 (y 917-923, with the bright channel inside the bone leading straight to it), a thinner band continues below it, slow-flowing veins are bright on T2, and the space behind L5 is normally the deepest. Two caveats on the "not fat" result: on the previews the blob is only about 2 x 5 pixels, and the lining-up is good to about a pixel.

**6. L5-S1 is dried out.** It reads 9% against 46-51%. The back edge is within 1-2 px (1 mm or less) of the vertebral line on this slice, which is inside the blur, so I can't confirm a midline herniation here. A tiny gray dot at (488-490, 951-954) is too small to trust. Height is roughly 7-8 mm at the back half, measured across a tilted disc, so that number is rough.

**7. L3 top endplate.** The edge tracer finds a 2.9 px (1.5 mm) dip at x 472 where the other endplates dip 0.7 to 1.9 px. It's a real but small difference, right at the resolution limit.

**8. Left L4-5 facet joint.** After glare removal the left joint shows a fluid-bright line about 8 mm long peaking at 57% of fluid, against about 4 mm peaking at about 32% on the right, and the bone just behind the left joint reads 12-31% against 5-13%. Thin fluid lines in these joints are common and the two joints may simply be cut at slightly different heights, so this is weak.

### What looks normal

- **Upper discs.** T12-L1, L1-2 and L2-3 are bright, well shaped and don't bulge.
- **Spinal cord.** It ends at lower L1 (y 645-655; box 512,600,538,660), which is the normal height, and its brightness is even (`N1_cord_tip_normal.png`).
- **Canal width.** No narrowing anywhere on the midline slice: the fluid sac is 16 mm deep at L2-3, 13.5 at L3-4, 17.6 at L4-5, about 14 behind upper L5 and 17 at L5-S1.
- **Bones.** The vertebrae line up with no slip. Marrow brightness is even at 25-30% at every level, with no bright bands next to the worn discs and no swelling signal on the STIR preview (`N2_previews_T2_T1_STIR_whole_spine.png`). L5 is slightly wedge-shaped, which is a normal shape for L5.
- **Bright ovals behind the fluid sac** (for example box 530,952,546,974) and the streaks between the spinous processes are fat: bright on T1, dark on STIR.
- **Muscles on the cross-section.** The raw photo makes the patient's left side look brighter, but that's glare. With it removed, the psoas, multifidus and erector muscles read the same on both sides (`N3_axial_whole_cross-section_glare_removed.png`).
- **Not anatomy.** The bright rosette at box 1120,845,1147,872 is the viewer's mouse cursor, and it hides a few millimetres of tissue next to the patient's right facet joint.

## 3. The one finding most likely to explain his pain

The fluid-filled tear in the back wall of the L3-L4 disc (finding 2), in a disc that has also dried out (finding 1). The outer ring of a disc has pain nerves, a tear like this is a recognised source of pain felt in the low back itself, and that matches a complaint of back pain with no leg pain mentioned. It's also the focal lesion I'm most sure is real.

My rough split is 40% for the L3-4 tear, 35% for the L4-5 lesion (finding 5), and 25% for everything else, meaning the dried L5-S1 disc, a facet joint, or something these two slices don't show. It's a close call. If the next axial slices show the L4-5 blob is a disc fragment or a cyst, it becomes the main suspect, because it would be the largest lesion and the only one pressing on the nerve sac.

## 4. What this photo can't tell, and what would settle it

**Can't be determined from this photo**

- Whether the L4-5 blob is disc material, a disc cyst or veins, and which side it lies on. It's seen on one midline slice only, and the one axial slice passes above it.
- Whether any disc herniates off to one side. There's one midline side view and one cross-section, so the nerve exits (foramina) and the sides of the canal at L3-4 and L5-S1 are unseen.
- Whether the L3-4 spot sits inside the disc wall or just under the ligament below it.
- Whether there's a stress fracture of the bony bridge at the back of a vertebra (pars defect), a common cause of back pain at 23. The axial slice is at disc height and misses the bridges.
- Whether a small piece of the vertebral rim has broken off behind L5 (limbus fragment). The gray focus at the disc corner is too small to call.
- Bone swelling at full resolution. I only have a thumbnail-sized STIR preview.
- Sacroiliac joints, which aren't on either slice.
- Level numbering, which needs a count from the top of the spine or the ribs.
- Whether the left facet finding is real.

**Images that would settle it**

1. **Axial T2 images 23 to 25 of the same series** (the displayed one is 22 of 25), with the matching axial T1. They pass through the lower L4-5 disc and upper L5, through the blob, and would show its side, its shape and whether it connects to the disc.
2. **The side-view slices either side of this one** (sagittal T2 images 8-9 and 11-12 of 19), which show whether the blob and the L3-4 spot are one-sided and whether any disc herniates off-centre.
3. **Full-size sagittal T1 and STIR at this same position.** T1 separates fat, fluid and disc; STIR shows bone swelling and confirms the tear.
4. **Axial slices through L3-4 and through L5-S1.** The 7-image axial series in the preview strip looks like the L5-S1 stack.
5. **A contrast-enhanced T1, only if 1 to 3 leave the blob unresolved.** Veins fill in completely, while a cyst or a loose fragment lights up only at its rim.
6. **Thin-slice CT or oblique views of L4 and L5, if a pars defect or a rim fragment is still suspected.**
