# When can a failure probability stop the line?

A logistic model of machine failure, scored and checked for calibration, on the synthetic UCI AI4I 2020 benchmark. The question is when a predicted probability may stop a line by itself, and when a person has to check.

## Dataset limitation

AI4I 2020 is a synthetic dataset. UCI built it to reflect industrial situations. It is not a historical record from a factory. The results show how the models behave on that benchmark. They are not field-validated failure probabilities, and they are not evidence for stopping real equipment.

Source and license: `SOURCES.md`. The data are CC BY 4.0.

## Question and model

Each run fails or survives. That is a Bernoulli trial. The failure probability is σ of a weighted sum of the temperature gap, mechanical power, and tool wear times torque, plus Type L and Type M. Type H is the reference. Those weights are the parameters.

Model A finds the parameters by ordinary maximum likelihood: every training run counts once. Model B uses balanced class weights. On the training runs a failure is weighted 15.08 and a survival is weighted 0.52, so a failure has about 29 times the weight of a survival. Both models are then scored with the ordinary log₁₀ likelihood. Higher is better. The calibration number is the average gap.

Runs are split by UDI, seed 42: 6,000 train, 2,000 validation, 2,000 locked test. The failure-mode flags are not used as inputs. The locked test was opened once. The parameters were not refit after that.

## What the fits say

On validation, Model A’s average gap is 0.0078 and its score is −116.08. Model B’s average gap is 0.3417 and its score is −452.97. Model B is overconfident: its mean predicted probability is about 38% against a failure rate of about 3.7%. The student’s conclusion, written before the locked test was opened, is on the page.

On the locked test, 67 of 2,000 runs failed. Model A’s average gap is 0.0109 and its score is −91.53. Model B’s average gap is 0.3515 and its score is −455.71. At a stop line of 0.50, Model A stops 3 runs, all real failures, and misses 64. Model B stops 559 runs, and 504 of those machines survived.

A later check, on validation only, adds the square of standardized power. It does not replace Model A and it does not use the locked test.

## Reproduce the published numbers

Do not run `scripts/fit_model.py` or `scripts/open_locked_test.py` again. The locked test is already sealed and scored. Those scripts refuse a second pass.

`app/results.json` was built in three steps:

1. `scripts/fit_model.py` fit Model A and Model B on train, scored validation, and sealed the locked test. A bin is marked `rough` when a Normal approximation would be thin: fewer than 5 expected failures or survivals at that bin’s average predicted probability. The page’s bin reading uses a Wilson interval instead, and the page does not display `rough`.
2. `scripts/open_locked_test.py` opened `data/locked_test.csv` once, checked the frozen parameters against the saved validation score, and wrote the public results. It now also attaches the square-power block below, still without using locked-test rows for that fit.
3. `scripts/power_square_validation.py` fits the extra square-of-power parameter on train and scores validation only. Run it to confirm the published `powerSquareValidation` block. It does not read the locked test and it does not write `app/results.json`.

```text
python scripts/power_square_validation.py
node tools/check.mjs
npm install
npm run dev
```

The website to upload is the `app/` folder. The thumbnail is `thumbnail/thumbnail.png`. The words for the 60-second video are in `video/VIDEO-SCRIPT.md` and `video/Video_Script.md`. Recording that video is still to do.

What the AI did, and what the student decided, is in `AI-NOTES.md`. The website rules are in `AGENTS.md`.
