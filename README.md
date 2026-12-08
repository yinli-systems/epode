# Epode

**Sparse mixture-of-experts language models, trained from scratch on a small compute budget.**

A final-year project at the School of Computer Science, University of Birmingham.

- **Four released base models**: Note 0.5B, Verse 1B, Canto 3.3B and Saga 7B, each trained on 47B to 112B tokens.
- **A 15B model in training**: Odyssey 15B (15.1B total / 1.87B active), planned for 1T tokens, now training on two NVIDIA B300 GPUs.
- **One architecture family**: sigmoid-routed experts with a shared expert, sliding-window plus global attention, and a logit soft-cap.
- **Everything in one place**: data pipeline, training stack, kernels, evaluation harness and release scripts.

---

## Training loss

![Training loss of every Epode model against tokens trained](assets/family_loss.svg)

Per-token training loss of every Epode model on one axis of tokens trained. Steps in a curve are changes of the data mix between training phases (decay, mid-training).

- **Note 0.5B, Verse 1B, Saga 7B**: pretraining, learning-rate decay and the mid-training of the released checkpoint.
- **Canto 3.3B**: the mid-training that produced the released checkpoint, starting from its 107.8B-token pretrained base.
- **Odyssey 15B**: the run in progress, updated as it trains.

The models use different tokenizers (Note / Verse 49k, Saga / Odyssey 15B 65k, Canto `cl100k_base`), so the curves show how each run progressed rather than a like-for-like comparison of loss values.

---

## Models

| Model | Total / active params | Tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | MBPP | Status |
|---|---|---|--:|--:|--:|--:|--:|--:|---|
| Note 0.5B | 0.49B / 0.17B | 47B | 58.44 | 35.66 | 11.79 | 5.00 | 15.24 | 6.80 | base |
| Verse 1B | 1.12B / 0.31B | 54B | 63.05 | 41.08 | 12.62 | 20.62 | 14.63 | 15.80 | base |
| Canto 3.3B | 3.30B / 0.87B | 112B | 67.35 | 47.22 | 19.44 | 42.68 | 18.90 | 30.80 | base |
| **Saga 7B** | 6.93B / 1.39B | 106B | **70.89** | **55.38** | **32.87** | **65.35** | **34.76** | **44.60** | base |
| Odyssey 15B | 15.1B / 1.87B | 82B so far | 65.50 | 43.37 | 19.80 | 38.82 | 33.54 | 32.00 | in training |

- The Saga 7B row is its final weight average (x24q).
- The Odyssey 15B row is the weight average of the seven checkpoints at steps 16,650 to 19,500 (about 82B tokens; HumanEval from steps 18,000, 18,500 and 19,000). It is a snapshot of a run that has finished about 8% of its pretraining.

![Epode base models across benchmark tasks](assets/epode_base_benchmarks.svg)

The same scores per task. Odyssey 15B is drawn hatched because it is still in training: its bars will move as the run continues.

---

## Architecture

| | Note / Verse / Canto / Saga | Odyssey 15B |
|---|---|---|
| Blocks | Sparse MoE: sigmoid-routed experts plus one shared expert | 26 layers (2 dense, 24 MoE), width 3072 |
| Experts | 44 to 64 routed experts per layer, top-4 (Canto top-8) | 80 routed experts, top-2, expert width 768 |
| Attention | Sliding-window layers interleaved with global-attention layers | Window 1,024, one global layer in four, 24 query / 4 KV heads, q/k RMSNorm |
| Output | Logit soft-cap | Logit soft-cap 30 |
| Training | 47B to 112B tokens | NorMuon for matrices, AdamW for embeddings and routers; 4M tokens per step, context 4,096 |

---

## Evaluation

- **Harness**: lm-eval 0.4.13, full test sets, greedy decoding.
- **avg8**: the mean of eight 0-shot commonsense and science tasks (HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ).
- **Other benchmarks**: MMLU (5-shot) and MMLU-Pro; GSM8K (8-shot chain-of-thought, strict match); HumanEval and MBPP, pass@1.
- **Contamination**: training data is filtered against the test and validation splits of every scored benchmark with a 13-gram index.

---

## Repository layout

| Folder | Contents |
|---|---|
| `pretrain_next/` | Odyssey 15B: data pipeline, filters and decontamination, training stack, run operations, evaluation and probes |
| `runs17/` | Saga 7B pretraining, evaluation and export |
| `saga7b_posttrain/` | Saga 7B post-training experiments (chat, code, pruning) |
| `posttrain_small/` | Post-training of Note, Verse and Canto |
| `research/` | Benchmark-gain predictor, audits and smaller studies |
| `release/` | Model cards and release scripts |
| `early_scripts/` | Early Note / Verse / Saga scripts: data builds, evaluation and analysis |
| `reports/` | Charts and data behind earlier reports |
| `tools/`, `tests/` | Utilities and tests |

---

## License

- **Code**: Apache License 2.0 (`LICENSE`).
- **Weights**: CC BY-NC 4.0, for research use (`MODEL_LICENSE.md`).
