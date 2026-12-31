# What 42.43% accuracy hides in four GRPO runs

**OLMo-2-0425-1B on GSM8K · Experimental report**

[Training code](training/README.md) · [GRPO implementation](training/src/grpo.py) · [Training loop](training/src/train_grpo.py) · [Evaluation](training/src/evaluation.py) · [Analysis](analyze.mjs)

At step 40, one run solved 342 of 1,024 math problems. Another solved just three. By step 200, the run that started with three correct answers had pulled ahead, 465 to 449.

We trained four copies of the same base model to see how much the learning curves differed and how often the models solved the same questions. The four runs averaged **42.43% validation accuracy** at step 200. Only **18.75% of questions** received a correct answer in all four final passes.

## An early ranking reversed

![Accuracy at ten-step intervals for all four training runs](trajectories.svg)

We evaluated every ten rollout steps and used the final measurement for each run. The first observed crossing of 25% ranged from step 40 to step 190. At step 50, the two lowest-scoring runs were still at 5.47% and 12.40%. Both finished above 34%.

| Seed | GPU pair | Step 40 | First ≥25% | Step 200 | Correct | Duration |
|---|---|---:|---:|---:|---:|---:|
| 0 | L40S | 20.90% | 50 | 46.19% | 473 | 43m 14s |
| 1 | A40 | 6.54% | 190 | 34.28% | 351 | 23m 39s |
| 2 | L40S | 33.40% | 40 | 43.85% | 449 | 42m 52s |
| 3 | L40S | 0.29% | 60 | 45.41% | 465 | 40m 56s |

The sample standard deviation of final accuracy was **5.52 percentage points**. Seeds 2 and 3 both ran on the same L40S pair. Their early gap narrowed and then reversed. The final difference was only 16 questions, with a single sampled answer per question. This comparison gives us a reason to be cautious about early stopping. It gives little evidence for ranking the two final policies.

## Which questions were solved consistently?

We matched questions and reference answers across the four final validation files. For each question we counted how many of the four sampled responses passed the grader.

![At step 200, 340 questions received no correct answers and 192 received four](agreement.svg)

Of 1,024 questions, **340** received no correct answer, **492** had a mixture of correct and incorrect answers, and **192** received four correct answers. The counts reconcile with the reported accuracy. Weighting each group by its number of successes gives 1,738 accepted responses out of 4,096.

These figures describe agreement across four observed outputs. Each output came from a separately trained policy and a fresh sample at temperature 1. We cannot tell from this design how much disagreement came from training and how much came from decoding. A useful follow-up would evaluate each saved policy several times on fresh questions with a common inference configuration.

## What the grader measured

The grader required a specific response format and an accepted final answer. It did not evaluate the validity of every intermediate calculation. Of the 2,358 rejected final responses, 2,074 passed the format check and 284 failed it. Some formatted responses may also have been rejected because of how the answer was written.

Seed 1 illustrates why we tracked formatting separately. At step 160, 1,008 outputs passed the format check and only 72 received credit. At step 200, format passes fell to 952 while accepted answers rose to 351. Among the 939 questions with valid formatting at both steps, 304 changed from rejected to accepted and 27 changed in the other direction. That accounts for 277 of the 279 net additional passes.

## Experimental setup

We used the published GRPO method [1] and the experimental protocol credited in [4]. We ran the training jobs, collected the measurements and performed the cross-run analysis reported here.

- **Model.** [OLMo-2-0425-1B](https://huggingface.co/allenai/OLMo-2-0425-1B) [2], revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`. All four runs started from the base weights.
- **Data.** We used the first 6,400 GSM8K [3] training questions and repeatedly evaluated the first 1,024 questions of the test split. We report these as validation results. We have no untouched test estimate.
- **Rollouts.** Each of 200 steps used 32 questions with eight sampled responses per question, a zero-shot `r1_zero` prompt, temperature 1 and a 512-token generation cap. Each run generated 51,200 training responses.
- **Optimization.** On-policy GRPO with a group mean baseline, group standard deviation normalization and a per-response average over generated tokens. AdamW used a learning rate of 0.00001, betas of 0.9 and 0.95, zero weight decay and gradient clipping at norm 1. Each optimizer batch contained 256 responses.
- **Evaluation.** Each run produced 21 validation passes, including step 0. We recomputed the aggregate metrics from 86,016 saved responses. The endpoint is the arithmetic mean of the four step-200 accuracies. We excluded a separate 50-step pilot.
- **Runtime.** PyTorch 2.10.0+cu129, Transformers 5.7.0 and vLLM 0.19.1. One GPU trained the policy and the other sampled responses. Seed 1 used an A40 pair with a different driver from the L40S host. Hardware and training seed were not independently varied, so the measured spread includes both effects.

## Compute and cost

The four run manifests sum to **2 hours 30 minutes 41 seconds** of two-GPU host time. The two rental invoices totaled **$3.835** including the pilot, setup, checks, transfers, storage and one model export. This is a historical charge for the two sessions. It excludes earlier prompting experiments, development time and any subsequent evaluations. Only the seed 1 inference weights were retained. The three other runs can be audited through saved measurements, but we cannot rerun their final policies from these records.

## Data

- [Validation trajectories](validation.csv) contain 84 observations. Accuracy, format and numeric match rates are fractions. Numeric match checks the last parsed number independently of the official score. The length limit column counts truncated outputs.
- [Run summaries](runs.csv) include elapsed seconds, the fraction of training responses with nonzero advantage and peak sampled memory in MiB.
- [Question agreement](agreement.csv) contains five counts. Their sum is 1,024. Multiplying each count by the corresponding number of correct runs and summing recovers the numerator of the final accuracy.

## Reproduce the analysis

Run [analyze.mjs](analyze.mjs) with Node.js 18 or newer from the repository root. No package installation, GPU or network connection is required.

```sh
node analyze.mjs
node analyze.mjs --write
```

The first command checks the 84 validation measurements against the run summaries, reconstructs the agreement histogram and compares both SVGs byte for byte with [the figure generator](figures.mjs). The second command regenerates both figures. Expected output includes a mean accuracy of 42.43%, a sample standard deviation of 5.52 percentage points and 192 questions answered correctly in all four runs.

[Joint outcomes](patterns.csv) count questions for each of the 16 possible combinations of accepted (1) and rejected (0) answers across the four final passes. The analysis checks that each column recovers that run’s accepted count. The public tables support aggregate verification. The training source and setup instructions are included. Raw responses and model weights remain private.

## References

1. Shao et al. [DeepSeekMath](https://arxiv.org/abs/2402.03300). Group Relative Policy Optimization.
2. Allen Institute for AI. [OLMo-2-0425-1B model card](https://huggingface.co/allenai/OLMo-2-0425-1B). Base model and tokenizer.
3. Cobbe et al. [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). GSM8K dataset.
4. Stanford CS336, Spring 2026. [Assignment 5, Alignment](https://github.com/stanford-cs336/assignment5-alignment). Source of the experimental protocol, prompt templates, grading utilities and starter infrastructure. The measurements and cross-run analysis above are our own.
