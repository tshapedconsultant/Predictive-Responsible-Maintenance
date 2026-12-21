# 60-second video

The words to read are below. The same script, with timings, is in `video/Video_Script.md`. 157 spoken words, about 63 seconds. Camera can stay off. Leave the stop slider at 0.50 and point at the locked-test table. Show the dataset-limitation box when you say the runs are synthetic.

| Seconds | Part | Words to say |
| --- | --- | --- |
| 0 to 9 | Why it is interesting | In a factory, stopping a line by mistake is brutally expensive. Can we trust a predicted failure probability to stop it automatically? |
| 9 to 35 | The probability story | Each run fails or survives: a Bernoulli trial. These runs are synthetic, not a factory log. The failure probability is sigma of a weighted sum of temperature gap, mechanical power, and tool wear times torque. Model A counts every run once. Model B upweights failures. The score is the log base 10 likelihood. Higher is better. Newton-Raphson, from scratch, not scikit-learn. The repository is on my GitHub. |
| 35 to 63 | Locked test, opened once | On a locked test of 2,000 runs, opened once, Model A wins on score, with an average gap near 0.01. Model B is overconfident. Its average gap is 0.35. At a stop line of 0.50, Model B stops 559 runs, and 504 of those machines survived. Model A stops 3, all real failures, and still misses 64. I would not let either probability stop the line by itself. |
