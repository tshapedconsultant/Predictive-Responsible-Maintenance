# AI notes

The model that wrote the code, the fit, the page, and these notes is **Grok 4.7** in Cursor. An earlier line in this file said only "Grok". That was the same session; the exact name is Grok 4.7.

## Student decisions (2 December 2026)

These are the student's decisions. They are not the agent's.

- Question: When a logistic regression predictive-maintenance model estimates a machine failure probability p from physical sensor stress, is that probability calibrated enough to trigger an automated plant stop, or is a class-weighted model systematically overconfident?
- Who cares: Industrial reliability engineers and AI governance teams deciding when an AI alert can automatically stop a line versus requiring a human check.
- Data: UCI AI4I 2020 Predictive Maintenance Dataset, file `raw_data/ai4i2020.csv`, 10,000 runs, about a 3.4% base failure rate, CC BY 4.0.
- Prior work the student stated: an earlier uncalibrated Random Forest pipeline (`Predictive-Responsible-Maintenance`) showed that `OSF_risk` and row-wise splits can leak the target and produce about 99% accuracy. The student has not previously fit a logistic regression probability model, a log10-likelihood score, or a calibration average gap on this data.
- Locked test rule: group runs by `UDI`. Drop `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` from the inputs. Split the groups 60% train, 20% validation, 20% locked test, seed 42. Fit on train, check validation, and do not open the locked test until the student says so.
- Guess 1: 80% sure that upweighting failures makes logistic regression overconfident by an average gap of more than 0.15, and gives a worse (more negative) log10 likelihood score than ordinary maximum likelihood.
- Guess 2: 75% sure that at the same temperature gap, mechanical power, and tool-wear times torque, Type L still has a higher failure probability than Type H.
- Model story, in the student's words: each run is a Bernoulli trial. The failure probability is σ of a weighted sum of standardized temperature gap, mechanical power, wear times torque, and indicators for Type L and Type M (Type H is the reference). Parameters are found by climbing the score on train. Model A is unweighted. Model B upweights failures. The first draft treated a bin count as binomial and drew a Normal band. That band was replaced: the count is a Poisson binomial, and the Wilson interval is a shared-chance approximation for the observed fraction. The average gap does not use the band.
- Page, chosen after validation: a plant-stop page. The student sets the probability that is allowed to stop the line. Validation and the locked test are counted separately.
- Conclusion from validation, in the student's words, recorded verbatim:

"Because Model B is severely overconfident (average gap 0.3417, score −452.97, predicting 37.8% average failure risk—and about 24% for Type H and 42% for Type L even at average stress—against a 3.65% actual failure rate), it must never trigger an automatic plant stop; and although Model A is well-calibrated (average gap 0.0078, score −116.08, placing average-stress failure near 1% for Type H and 1.8% for Type L), only 4 validation runs exceed a 0.50 predicted probability, meaning high-risk alerts sit in a sparse tail that should trigger a human check rather than an unconditional automatic shutdown."

## What Grok 4.7 did

- Read `AGENTS.md`, `AI-POLICY.md`, `README.md`, and `tools/check.mjs`. Did not edit `package.json`.
- Copied the student's existing AI4I file into `raw_data/ai4i2020.csv`. Recorded the UCI source and CC BY 4.0 license in `SOURCES.md`. Removed the starter example `app/flips.json` from `app/` and from `SOURCES.md`.
- Wrote the plain-language model story at the top of `scripts/fit_model.py`, then the fitting code.
- Choices made while implementing the student's story, fixed before validation scores were read:
  - Failure weight on train = n / (2 × number of training failures). Survival weight = n / (2 × number of training survivals).
  - The three stresses are standardized with the training mean and the training root-mean-square (divide by n).
  - Probability bins are 0.1 wide. The average gap is the run-weighted mean of the absolute bin gaps.
  - Both models are compared with the ordinary log10 likelihood. Model B's weights are used only to find its parameters.
- Ran a simulated self-check, labeled simulated and kept separate from the machine data. It passed (largest parameter error 0.149).
- Each UDI appears once. The cut is 6,000 train, 2,000 validation, 2,000 locked test. Seed 42.

## Validation results, computed by Grok 4.7 before the locked test was opened

Training stresses: temperature gap mean 10.00 K (sd 0.99), power mean 6285 W (sd 1058), wear×torque mean 4326 (sd 2822).

Model A parameters (log-odds): intercept −4.6365, temperature gap −0.6163, power 0.7142, wear×torque 0.6931, Type L 0.6138, Type M 0.2167.

Model B parameters (log-odds): intercept −1.1463, temperature gap −0.5585, power 0.2035, wear×torque 0.5631, Type L 0.8037, Type M 0.3947. A training failure is weighted 15.08. A training survival is weighted 0.52.

| | Train score | Train average gap | Validation score | Validation average gap |
| --- | ---: | ---: | ---: | ---: |
| Model A, unweighted | −305.55 | 0.0100 | −116.08 | 0.0078 |
| Model B, class-weighted | −1379.64 | 0.3518 | −452.97 | 0.3417 |

Scores are log10 likelihood. Higher is better. The constant training failure fraction scores −379.36 on train, so Model A's stresses raise the training score.

On validation, Model A's mean predicted probability is 0.0334 and the failure fraction is 0.0365. The average gap is 0.0078. Above a predicted probability of 0.5, validation has 4 runs.

On validation, Model B's mean predicted probability is 0.3782 and the failure fraction is 0.0365. The average gap is 0.3417. The gaps in the populated bins are positive, so the model is overconfident. Its validation score (−452.97) is worse than Model A's (−116.08).

At the training-average stresses, Model A gives Type H probability 0.0096, Type M 0.0119, and Type L 0.0176. Model B gives 0.241, 0.321, and 0.415. Both fits have a positive Type L parameter.

Guess 1 holds on validation. Guess 2 holds in the fitted parameters. The meaning of those numbers for a plant stop is the student's sentence above, not the agent's.

## Locked test, opened once after the student's sentence

Grok 4.7 checked that the frozen parameters reproduced the saved validation scores, then read `data/locked_test.csv` once. Parameters and standardization were not refit. The seal hash matched.

| | Locked-test score | Locked-test average gap | Mean predicted | Failure fraction |
| --- | ---: | ---: | ---: | ---: |
| Model A | −91.53 | 0.0109 | 0.0336 | 0.0335 |
| Model B | −455.71 | 0.3515 | 0.3848 | 0.0335 |

67 of 2,000 locked-test runs failed. Model A reaches 0.50 on 3 runs. At a stop line of 0.50, Model A stops 3 runs, all real failures, and misses 64 failures. Model B stops 559 runs, of which 504 survived.

On the locked test, 3 runs carry the RNF flag and 1 of them failed. 18 failures were above 9,000 watts (Model A's average probability for them was 0.24). 2 failures were below 3,500 watts (Model A's average probability for them was 0.0007).

Grok 4.7 then wrote `app/results.json`, `app/App.tsx`, `app/App.css`, and `thumbnail/thumbnail-template.svg`. The recording script is `video/Video_Script.md`. The page quotes the student's validation sentence and keeps validation counts separate from the locked test.
## Video script

The student supplied a 136-word script, drafted with Gemini. Grok 4.7 checked the locked-test numbers and saved it as `video/Video_Script.md`. That draft is no longer the script to read. The updated words are in the next section.

## Feedback applied on 5 December 2026

The student asked Grok 4.7 to apply a review. These choices are recorded here so the write-up stays honest.

- The unused function `public_model` in `scripts/open_locked_test.py` was deleted. It was not called. The locked test was not opened again.
- The bin band in `scripts/fit_model.py` is now a Wilson interval for the observed failure fraction, with z = 1.96. It stays between 0 and 1. The old Normal band could fall below 0. The published bin readings in `app/results.json` were checked against the saved counts. None of them changed. The average gap was not recomputed from the raw locked-test file. Saved band endpoints in `data/train_validation_report.json` were rewritten from the saved failure counts. Parameters were not refit.
- The review suggested that Model A at a cost line of 0.10 or 0.15 has the same recall as Model B at 0.50. The saved threshold table says otherwise. On the locked test, Model A at 0.10 catches 40 of 67 failures and falsely stops 119 machines. At 0.15 it catches 29 and falsely stops 61. Model B at 0.50 catches 55 and falsely stops 504. The page states those counts. It does not say the recalls match. The cost line C_stop / (C_stop + C_miss) is an example, not a parameter fit from the data. 0.10 means a missed failure is counted as nine times a false stop. 0.15 means about 5.7 times.
- Model B’s intercept is 3.49 log-odds higher than Model A’s. The natural log of the training weight ratio 15.08 / 0.52 is 3.37. The other parameters also move, including power from 0.7142 to 0.2035. The page says this, so the shift is not described as exact.
- A squared power term was fit on train and scored on validation only. Locked-test rows were skipped. The square parameter is 0.7793 and the straight power parameter falls to 0.0942. The validation score rises from −116.08 to −98.74. The average gap goes from 0.0078 to 0.0095. Mean predicted probability is 0.0355. On 7 validation failures below 3,500 watts, the average probability rises from 0.0012 to 0.72. On 8 failures above 9,000 watts, it rises from 0.18 to 0.62. This check does not replace Model A and was not applied to the locked test.

## Feedback applied on 5 December 2026, second pass

The student asked Grok 4.7 to apply a review only where it held.

- The logistic page now says that a bin count is a Poisson binomial, because the runs in a bin do not share one failure chance. The Wilson band is a shared-chance approximation for the observed fraction, not an exact test of each run. The average gap is unchanged. Parameters were not refit, and the locked test was not opened.
- `scripts/fit_model.py` used to rewrite `data/locked_test.csv` and set `opened` and `scored` back to false on every run. A second call now stops before writing if the csv or the seal already exists. The real locked-test file was not rewritten. Its hash is still `981c885b392f593074cb89075112423f1f5ed3e982b8ae65cc2fa5f27c0eecdb`. The copy of the seal inside `data/train_validation_report.json` now says opened and scored, matching `data/locked_test_seal.json`. Parameters were not refit.
- Tool wear times torque is described on the page as a proxy for wear under load.
- The Random Forest repository is a different experiment (about 8,000 / 2,000). Its calibration is not claimed from this logistic fit.

## Final page polish, 14 December 2026

Grok 4.7 wrapped each score chart and each reliability chart with its caption in a `figure`. The reliability legend sits above the plot so the probability axis label does not meet the ticks. The validation heading is “Conclusion from validation”. The locked-test note now names both underconfident bins from `app/results.json`: 0.3 to 0.4 (15 runs, predicted 0.34, 9 failures) and 0.4 to 0.5 (4 runs, predicted 0.46, 4 failures). Both script notes point at `video/Video_Script.md`. Parameters, `app/results.json`, and the locked test were not changed.
- The page now has a client-side “Try a machine run” explorer. It standardizes a hypothetical sensor reading with the frozen training means and standard deviations in `app/results.json`, then applies the frozen Model A and Model B parameters. It does not refit either model and it does not open the locked test.
- The student asked for more air in the text. Line height, paragraph gaps, table padding, and the spacing inside the explorer and the “What didn’t work” box were increased. The longest explanations were split into shorter paragraphs. The wording, the student’s validation conclusion, the parameters, and the locked test were not changed.

## Final review and video script, 14 December 2026

The student asked for a final review and an updated video script. Grok 4.7 did not refit the models and did not open the locked test again.

The earlier spoken line “at a 0.55 threshold, it triggers 422 stops, versus 2” matches the locked-test table. The next line did not. It said the 3 runs at 0.50 were “too few to be sure.” Those 3 stops were all real failures, and 64 failures stayed below the line. The script now says that, with the slider left at 0.50. Model B at that line stops 559 runs, and 504 of those machines survived. `video/Video_Script.md` and `video/VIDEO-SCRIPT.md` now use the same words, 138 of them.

The page already states the question, the Bernoulli story, the parameters, the log10 score, the average gap, the student’s validation sentence, and locked-test counts kept separate from validation. The thumbnail is `thumbnail/thumbnail.png`. Recording the video and uploading the site are still the student’s steps.

## Review applied, 14 December 2026

The student asked Grok 4.7 to apply a review where it held. Models were not refit. `data/locked_test.csv`, the seal, and `app/results.json` were not rewritten.

- The page and `SOURCES.md` now say AI4I 2020 is a synthetic benchmark, not a factory log. The video script says the same in one sentence.
- The introduction no longer says Model B counts a failure about 15 times a survival. The training weights are 15.08 and 0.52, so a failure has about 29 times the weight of a survival. The natural log of that ratio, 3.37, is unchanged.
- `scripts/fit_model.py` again marks a bin `rough` when expected failures or survivals at the bin’s average probability are below 5. That matches the flags already in `app/results.json`. The page still reads bins with a Wilson interval and does not display `rough`.
- `scripts/power_square_validation.py` refits only the validation-only square of standardized power. Run on 14 December 2026, it matched `powerSquareValidation` in `app/results.json` and wrote nothing. It does not read the locked test. `scripts/open_locked_test.py` now attaches that block when it builds results, so a first open would not omit it. That script was not run.
- The explorer starts and resets at the training means in `app/results.json`: 9.9958 K, 6284.8243 W, and 4325.9107 min·Nm. Its comparison says “Meets stop threshold” or “Below stop threshold”.
- The opening model note in this file no longer leaves a Normal band as the final method. `README.md` now describes this project.
- `node tools/check.mjs` was run after these edits.
- The Wilson warning stays on the page: the interval is a binomial approximation for the observed fraction in a bin, and it is not an exact Poisson-binomial test. The same sentence sits under the calibration charts.
- The explorer sliders use `step="any"` so the thumb can sit on the exact training means. Arrow keys and drags still move by 0.1 K, 100 W, and 250 min·Nm. Reset returns to the exact means.
- `scripts/power_square_validation.py` no longer imports `train_center_scale`. It reads the training mean and standard deviation from `data/train_validation_report.json`. In “What didn’t work”, the locked-test average gap 0.3515 and the validation score −116.08 now come from `app/results.json`. The student’s validation sentence is still quoted as written.

## Video line, 21 December 2026

The student asked to say that the logistic fit is Newton-Raphson written from scratch, not scikit-learn, and that the repository is on their GitHub. That matches `scripts/fit_model.py`: `fit_logistic` builds the gradient and Hessian of the weighted Bernoulli log-likelihood, solves the Newton step with its own linear solver, and halves the step when the score does not rise. The scripts do not import scikit-learn. Both video scripts now include that sentence. The models were not refit, and the locked test was not opened.
