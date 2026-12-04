import re
s=open('paper.html',encoding='utf-8').read()
def must(a,b):
    global s
    assert s.count(a)==1,(a[:60],s.count(a)); s=s.replace(a,b)
# renumber old figures: 2->3, 3->4, 4->6, 5->7, 6->8
mp={'2':'3','3':'4','4':'6','5':'7','6':'8'}
s=re.sub(r'Figures? \d(?:(?:, | and )\d)*',lambda m:re.sub(r'\d',lambda d:mp.get(d.group(0),d.group(0)),m.group(0)),s)
# authors
must('<p class="auth">Alexandru Giurea</p>','<p class="auth">Alexandru Giurea<sup>1</sup> and Claude<sup>2</sup></p>')
must('Independent research &middot; 2 December 2026 &middot; Preprint, not peer reviewed','<sup>1</sup>Independent researcher &nbsp;&middot;&nbsp; <sup>2</sup>Claude Fable 5.2, a large language model made by Anthropic<br>3 December 2026 &middot; Preprint, not peer reviewed')
# new figure 2
must('On image 10 only its edge is in the slice, as a small pale pocket at about three quarters of fluid brightness.','On image 10 only its edge is in the slice, as a small pale pocket at about three quarters of fluid brightness; Figure 2 sketches why two neighbouring slices can show the same lesion so differently.')
must('<h2>3. Methods</h2>','''<figure>
%%GEOM%%
<figcaption><b>Figure 2.</b> Why the slice matters. A sagittal MRI series cuts the spine into parallel sheets, here 5 mm apart. The cyst sits to the right of the midline, so the sheet shown in photo 2 (slice 9) passes through its middle, while the sheet shown in photo 1 (slice 10) only grazes its edge. The drawing is a schematic built from the report and the slice positions printed in the viewer; the cyst's true width was not measured.</figcaption></figure>

<h2>3. Methods</h2>''')
# continuity
must('<p><b>Readers</b> worked alone.','<p>Readers worked alone.'); must('<b>Skeptics</b> received','Skeptics received'); must('<b>Chairs</b> received','Chairs received')
must(' Location had to be verified on the pixels.</p>\n<p>Grading was blind',' Location had to be verified on the pixels. Grading was blind')
must('ranked a cyst first (Table 3).','ranked a cyst first (Table 3, Figure 5).')
must('<figure><img src="fig/fig3_blind_crop_photo1.png"','''<figure>
%%GRID%%
<figcaption><b>Figure 5.</b> Round-one scores at a glance. Each cell is one agent's answer, with the blind grader's score in bold and the strict score in brackets. Only the row that was told the level is blue throughout; the decoy row contains both the best and the worst answer of the round.</figcaption></figure>

<figure><img src="fig/fig3_blind_crop_photo1.png"''')
must(' the reader who was right. No chair scored',' the reader who was right. Review did not rescue these answers: no chair scored')
must('team. Two chairs scored below it on the strict reading.','team, and two chairs scored below it on the strict reading.')
must('<p>Knowing the answer, the orchestrating model could point','<p>The orchestrating model also attempted the first photo itself, unblinded. Knowing the answer, it could point')
must('in photo 1. It could not show from that slice','in photo 1, but it could not show from that slice')
must('<p>No reader exceeded 55% for discal cyst, and all','<p>The readers were confident about the place and cautious about the name (Figure 9). No reader exceeded 55% for discal cyst, and all')
must('<h2>6. Discussion</h2>','''<figure>
%%R2%%
<figcaption><b>Figure 9.</b> Round-two confidence. For each unhinted reader, the probability it gave to its leading diagnosis (discal cyst, blue) and to its runner-up (grey; a migrated disc fragment for five readers and a root-sleeve cyst for Pesto), with the side it inferred. The report says right paracentral.</figcaption></figure>

<h2>6. Discussion</h2>''')
must(' not the reader.</p>\n<p>Detection and characterisation came apart. On the first photo',' not the reader. Detection and characterisation came apart: on the first photo')
must(' the calibrated one. A hint moved the label, not the box. The strong hint did not',' the calibrated one.</p>\n<p>A hint, in turn, moved the label and not the box. The strong hint did not')
must('<p>A wrong hint was costly. The decoy named',' A wrong hint was correspondingly costly. The decoy named')
s=s.replace(' mostly measures the hint.</p>\n A wrong hint',' mostly measures the hint. A wrong hint')
must(' in language models [3,4]. Review structure did not add accuracy. Skeptics',' in language models [3,4].</p>\n<p>The review structure did not add accuracy either. Skeptics')
must(' improves accuracy [5].</p>\n<p>Uncertainty was reasonable. Round-two readers',' improves accuracy [5]. Where the evidence was good, on the other hand, the readers\' uncertainty was reasonable. Round-two readers')
must(' its own conclusion. What the model did not do. It under-read',' its own conclusion. The model also had clear shortcomings: it under-read')
must(' relative to the radiologist in both rounds. It also never',' relative to the radiologist in both rounds, and it never')
must(' and nothing else did.</p>\n<p>Three practical points',' and nothing else did. Three practical points')
must('<p>The author conceived the question','<p>The first author conceived the question')
must(' under the author\'s direction. Figures',' under the first author\'s direction. Claude is listed as an author at the first author\'s request, to reflect its actual share of the work; most journals do not accept AI systems as authors, and responsibility for the content rests with the human author. Figures')
must('Figures 1, 4, 7 and 8 are unedited outputs of reader agents.','Figures 1, 4, 7 and 8 are unedited outputs of reader agents, and Figures 2, 3, 5, 6 and 9 were drawn by Claude from the study data.')
must('an acquaintance of the author who','an acquaintance of the first author who')
must('held privately by the author and','held privately by the first author and')
open('paper.html','w',encoding='utf-8').write(s)
print(sorted(set(re.findall(r'Figures? [\d, and]+\d',s))))
