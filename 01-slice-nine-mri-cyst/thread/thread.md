# X thread: Slice Nine / vibe research (version 2)

Backup of the draft sitting in the X composer. Cards are built by `v2/make.py`.

**1** (image: v2/1_hook.png)

I used 28 Claude Fable 5.2 agents to do what I think will be normal by 2027: vibe research.

My friend's MRI was read as 3 herniated discs. A second doctor found a cyst the first read missed.

So I ran a blind study to see if AI could catch it from a phone photo 🧵

**2** (image: v2/2_story.png)

Quick backstory. My friend had weeks of back pain and was told it was three herniated discs. Then a second doctor scrolled one image over on the same scan and spotted a cyst pressing on a nerve.

All I had were two phone photos of that screen, so that's what the AI got too.

**3** (image: v2/3_setup.png)

The setup: 28 agents, each working alone with no idea what the answer was. Some got no hint, some got a small one, some got a strong one, and a few got a wrong hint on purpose, because I wanted to see if they'd just agree with me.

A separate agent graded everything blind.

**4** (image: v2/4_result1.png)

The first result surprised me. On the first photo, 19 out of 20 answers pointed at the exact spot where the cyst sits, so they clearly saw it.

But without a hint, every single reader decided it was probably a normal vein. They could find it, they just couldn't tell what it was.

**5** (image: v2/5_result2.png)

Then I gave 6 brand new agents the photo from the next slice over, only 5 mm away, with zero hints.

All 6 called it a cyst and said it was the most likely cause of his pain. Same model, same question, and the only thing I changed was the image.

**6** (image: v2/6_loaf.png)

That's when it clicked for me. An MRI is cut into slices like a loaf of bread. If the knife goes through the raisin you see the whole raisin, and if it lands 5 mm over you only catch the edge.

On that first photo the AI was basically staring at the edge of the raisin.

**7** (image: v2/7_surprises.png)

Two more things I didn't see coming.

The wrong hint worked: 2 of the 5 agents who got it followed me to a perfectly healthy disc.

And teams weren't better than solo agents. The "skeptic" I added sometimes talked the team out of the right answer.

**8** (no image)

Now the honest part. This is one patient, one model and one afternoon, so treat it as a pattern worth testing properly and nothing more. It's definitely not medical advice, and the real diagnosis came from doctors before I ran any of this.

**9** (image: v2/8_definition.png)

This is why I think vibe research is going to be huge. I don't have a lab or a research team. I had a question I cared about, a team of agents to do the legwork, and a design that kept them honest: blind readers, decoy hints and a grader that didn't know who wrote what.

**10** (image: 8_paper.jpg)

Everything is open to explore:

- all 28 agent notebooks
- the 1,780 image crops they made
- the full paper (PDF)

https://slice-nine-iota.vercel.app

Built with Claude. What question would you vibe research?
