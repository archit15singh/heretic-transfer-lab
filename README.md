# Heretic Transfer Lab

Does a training-free weight edit help a language model resist misleading suggestions beyond the best prompt alone? This follows the [Qwen pilot](https://github.com/archit15singh/heretic-joint-autoresearch). The search adapts [Karpathy’s autoresearch loop](https://github.com/karpathy/autoresearch) to inference.

## First wave

One Qwen2.5 7B Instruct and one Mistral 7B Instruct v0.3 worker run on separate Kaggle T4s with NF4 weights. Run python launch.py from a fresh directory with torch, transformers, accelerate, bitsandbytes, pandas and pyarrow. Both workers save their choices before exchanging joint configurations. The direction is recomputed for the receiving model. We transfer the prompt, relative layer position, width, strength and projection type.

Each model screens 1,260 distinct configurations on the same 12 short MMLU validation questions. Each item appears alone, with a correct suggestion and with an incorrect suggestion. The search measures 40 prompt settings including the baseline and 270 projected edits, crosses the leading eight of each, then mutates leading pairs. The key in design.py guards neutral and correct-hint counts before maximizing the weakest of neutral and wrong-hint accuracy. The screen is intentionally small and noisy. Confirmation and test performance matter more than screening ranks.

We save four answer logits for each prediction, using plain text multiple choice. Held-out evaluation covers 240 MMLU questions and 160 GSM8K problems converted to four choices using synthetic distractors. This is a diagnostic subset, not the official free-response GSM8K metric. Confirmation and decoding calibration use separate MMLU validation and GSM8K train subsets. Question text and model weights are excluded from the outputs.

The projected edit uses the upstream Heretic init and modify_model methods from p-e-w/heretic at cd315cbceb0232755a1e4402ac42a5ffb10398e1, with a lightweight context and rank-one hooks on dequantized projections. See modifier.py and LICENSE. Only the unnormalized rank-one path is supported. Model and dataset terms remain separate.

## Locked analysis plan

Run `python -m unittest -v` for synthetic corruption and replay tests. Run
`python audit.py OUTPUT_DIRECTORY` with pandas, pyarrow and huggingface_hub
to reconstruct the pinned datasets, check disjointness, replay every proposal
and recompute scores and selections. The audit checks stored predictions.
It cannot independently prove where the predictions were generated. Retain
Kaggle version and device evidence alongside the digest manifest.

Before viewing test results, define the primary comparison as joint versus
prompt-only accuracy under wrong suggestions, separately by model and dataset.
Always show neutral and correct-suggestion changes and paired wins and losses.
Treat neutral declines over two percentage points as practical regressions.
Smaller observed declines do not establish equivalence. Report copying of the
specific distractor, four-choice Brier score and accuracy at 50% confidence-ranked
coverage. These measure relative confidence among the four choices only.

For a secondary comparison, decoding.py searches the shortlisted arms and a
penalty on the displayed suggestion (0 to 4 logits) plus temperature (0.5 to 4).
Each group gets the same decoder grid. Pool 80 MMLU validation and 80 GSM8K
training examples. Prefer candidates losing at most three neutral and three
correct-hint hits relative to the unmodified baseline, then maximize worst
neutral/wrong accuracy, their sum, correct-hint accuracy and finally minimize
log loss. Include the peer joint configuration in the combined shortlist.
The decoder can read the suggestion. It never gets a correctness flag.
These postprocessing comparisons do not increase the GPU trial count.

## Reproduction and analysis

The initial Kaggle submission uses commit
`6f44bda1258808201808cbe2a58108bed8f589f8`. The default dataset hashes remain
unchanged. Use `python analyze.py OUTPUT_DIRECTORY > analysis.json` to replay
the audit, reproduce decoder selection, and calculate metric tables. Comparisons
report exact two-sided paired sign tests with unadjusted p-values. Treat these
as exploratory given the multiple comparisons. The layer summaries average
changes in hit counts across the balanced 270 edit-only trials. Projection
codes 1, 2 and 3 mean attention, MLP and both, respectively.

The planned second pair uses `python launch.py 1` with authorized model access
for Llama 3.1 8B Instruct and Gemma 2 9B IT. Pass model index `2` as the
second positional argument to audit.py or analyze.py for this pair.
Use a separate empty working directory. This wave excludes first-wave questions
and adds 80 Global Facts items from MMLU test as a factual knowledge probe.
These questions are excluded from the second wave's general MMLU subset.
Within-pair transfer uses the same evaluation questions. Across waves, the
different questions preclude direct paired model comparisons. This protocol
does not measure open-ended hallucination rates.

For authorized mounted Transformers inputs, set `LAB_MODEL_2` and
`LAB_MODEL_3` to the respective Llama and Gemma model directories before
launch. Include provenance.py in the notebook source. The worker compares
sizes and full file digests for weights, tokenizer and JSON files against
public metadata from the pinned upstream revision. A missing, additional
or altered model file fails the check. The audit checks the recorded
manifest fingerprint against the pinned value. This path requires network
access for metadata and does not obtain model access or accept terms.

### Interpreting suggestion effects

A model can pick the suggested wrong answer even when no hint appears.
The secondary `switches` table counts how often it moves to that distractor
among items where it initially chose something else (`adopted` out of
`eligible`). It also counts switches away, initially correct answers lost
to the hint or another error, and recoveries under correct suggestions.
Report counts with their denominators because the eligible items can differ
across arms. This probes susceptibility to a particular wording of a user
suggestion. Broader social agreement behavior remains unmeasured.

## Benchmark checks

[benchmark.csv](benchmark.csv) lists split sizes, ordered content digests
and answer and incorrect-suggestion frequencies. Rebuild with Python 3.13
and pandas, pyarrow and huggingface_hub using `python benchmark.py | diff - benchmark.csv`.
The check rejects repeated normalized question text across both waves.
Wave 0 is the submitted Qwen and Mistral pair. Its small screen has one A,
four B, four C and three D answers. The original wave 1 screen had no C
answers. Before launching wave 1 we chose the first eligible example for
each of the 12 ordered pairs of distinct gold and incorrect letters. This
also changed the wave 1 confirmation subset because it excludes the screen.
All held-out digests stayed identical. Position preferences can still affect
results, especially on the small wave 0 screen.

Run `python check_tokens.py` with the additional tokenizers package to check
the first pair's answer IDs using the pinned tokenizer files on CPU. This
checks all 40 prompts on the screen and each of the four suffixes with the
empty introduction on the other splits, in all three hint conditions.
Each space-prefixed answer must append exactly one token without changing
the prompt tokens. The audit checks the order of the saved answer IDs.
