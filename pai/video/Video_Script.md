# 60-second video script

**Spoken length:** 157 words, roughly 63 seconds.
**Read this file.** `video/VIDEO-SCRIPT.md` has the same words.
**Say the numbers as words:** “point zero one”, “point three five”, “point five zero”, “five hundred fifty-nine”, “five hundred four”, “sixty-four”.

The stop slider can stay at 0.50. That is the line these words describe. Do not move it to 0.55 while speaking: at 0.55 the locked test does show 422 stops against 2, but that is not the sentence below.

---

## [0:00–0:09] Why a false stop matters (22 words)

*Visual: title of the page.*

> In a factory, stopping a line by mistake is brutally expensive. Can we trust a predicted failure probability to stop it automatically?

## [0:09–0:35] The model (67 words)

*Visual: the opening paragraphs, then the dataset-limitation box. If there is time, drag one slider in “Try a machine run”. Those probabilities use the frozen parameters. Do not say that the model is being refit.*

> Each run fails or survives: a Bernoulli trial. These runs are synthetic, not a factory log. The failure probability is sigma of a weighted sum of temperature gap, mechanical power, and tool wear times torque. Model A counts every run once. Model B upweights failures. The score is the log base 10 likelihood. Higher is better. Newton-Raphson, from scratch, not scikit-learn. The repository is on my GitHub.

## [0:35–0:63] Locked test, opened once (68 words)

*Visual: locked-test calibration chart, then the plant-stop table with the slider still at 0.50. Point at the locked-test table, not the validation table.*

> On a locked test of 2,000 runs, opened once, Model A wins on score, with an average gap near 0.01. Model B is overconfident. Its average gap is 0.35. At a stop line of 0.50, Model B stops 559 runs, and 504 of those machines survived. Model A stops 3, all real failures, and still misses 64. I would not let either probability stop the line by itself.
