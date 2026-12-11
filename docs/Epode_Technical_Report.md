# Epode: Compute-Efficient Pretraining of a Sparse Mixture-of-Experts Model Family from 0.5B to 15B Parameters

*Technical report, draft of 2026-12-11. School of Computer Science, University of Birmingham (final-year project).*

## Abstract

We describe Epode, a family of five sparse mixture-of-experts (MoE) language models trained from scratch by a single undergraduate on a small compute budget:

| Model | Total / active parameters | Training tokens | Hardware |
|---|---|---|---|
| Note | 0.49B / 0.17B | 47.2B | NVIDIA B300 |
| Verse | 1.12B / 0.31B | 54.5B | NVIDIA B300 |
| Canto | 3.30B / 0.87B | 112.4B | H100 cluster, then B300 |
| Saga | 6.93B / 1.39B | 105.9B | NVIDIA B300 |
| Odyssey | 15.1B / 1.87B | 1T planned, 102.8B so far | NVIDIA B300 |

**Compute.** The four completed models together used about 1.8 × 10²¹ training FLOPs: roughly 380 B300 GPU-hours plus at most about 800 H100 GPU-hours.

**Saga 7B.** The largest completed model reaches avg8 70.8, MMLU 55.4, MMLU-Pro 32.8, GSM8K 65.4 and HumanEval 34.8 under a single public harness (lm-eval 0.4.13). That is above Llama-2-7B, DeepSeek-LLM-7B and OLMo-7B-0724 on every one of these benchmarks, with about 80× less training compute than Llama-2-7B. Against OLMoE-1B-7B, the open MoE closest in active size (1.3B), it scores +13.5 MMLU-Pro and +14.1 GSM8K with about 2% of its training tokens.

**Training stack.** The stack reaches 40–48% model FLOPs utilisation (MFU) on Saga and 56–57% on Odyssey (BF16-peak convention, §3.3).

**Contents.** We report:
- the architecture and its scaling across five sizes;
- the training infrastructure and a careful MFU and token accounting for every model, reconciled against the original training logs;
- the data pipeline and its decontamination;
- evaluation under one harness;
- findings from training, including a router-oscillation failure and its fix, the effect of checkpoint averaging, and the limits of evaluation-format data.

---

## 1. Introduction

Open base models in the 1–8B range are typically trained on 2–18T tokens with thousands of accelerator-days. This project asks how far a carefully engineered sparse MoE family can go with roughly a thousand GPU-hours, and where the gains come from.

**Contributions**
1. **A family of five sparse MoE models** sharing one architecture (§2), spanning 0.17B to 1.87B active parameters.
2. **A training stack** for one or two GPUs per run:
   - DiLoCo-style low-communication training across pods and across continents;
   - FP8 expert GEMMs, FlashAttention-4 and fused kernels;
   - optimiser-state offload, so a 15B-parameter model trains on a single 275 GB GPU;
   - bit-exact continuation checks when moving between hardware (§3).
3. **An auditable compute account.** Tokens per training stage (§4) and MFU under a single convention for every model (§3.3), each traced to the original training logs, with earlier inconsistent figures reconciled (Appendix A).
4. **A data pipeline** with 13-gram decontamination against 120 evaluation sets, held-out bits-per-byte (BPB) sets, and a debiased evaluation-format data pool (§5).
5. **Evaluation under one harness** against public base models (§6), and training findings that we believe transfer to other small-budget runs (§7).

---

## 2. Model family and architecture

All five models use one decoder-only design:

- **MoE blocks.** Sigmoid-routed experts plus one always-active shared expert. The first one (small models) or two (Saga, Odyssey) layers are dense.
- **Attention.** Grouped-query attention with 128-dimensional heads. Sliding-window attention (window 1,024) is interleaved with full global attention every fourth layer. Each attention block has one additional *d × d* projection, counted in the active parameters below.
- **Output.** Logit soft-capping at 30; SwiGLU feed-forward blocks.
- **Odyssey additionally** applies RMSNorm to queries and keys.

| | Note | Verse | Canto | Saga | Odyssey |
|---|--:|--:|--:|--:|--:|
| Layers (dense + MoE) | 14 (1 + 13) | 16 (1 + 15) | 24 (1 + 23) | 24 (2 + 22) | 26 (2 + 24) |
| Width *d* | 1,024 | 1,280 | 1,536 | 2,048 | 3,072 |
| Query / KV heads | 8 / 2 | 10 / 2 | 12 / 4 | 16 / 4 | 24 / 4 |
| Routed experts × width | 46 × 192 | 48 × 320 | 64 × 384 | 44 × 1,024 | 80 × 768 |
| Experts per token (top-k) | 4 | 4 | 8 | 4 | 2 |
| Shared expert width | 768 | 1,280 | 1,536 | 2,048 | 1,536 |
| Dense FFN width | 2,048 | 3,072 | 4,096 | 6,144 | 9,216 |
| Vocabulary | 49,152 | 49,152 | 100,352 (cl100k) | 65,536 | 65,536 |
| Pretraining context | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 |
| **Total parameters** | 0.49B | 1.12B | 3.30B | 6.93B | 15.1B |
| **Active parameters N** | 0.170B | 0.312B | 0.871B | 1.395B | 1.875B |

**Why these shapes.** Odyssey's shape came from a throughput sweep of 19–23B configurations on B300, using six-layer proxies:
- MFU rises with width: about 49–50% at *d* = 3,072 against about 45% at *d* = 2,048–2,560.
- Finer-grained experts cost throughput: 128 experts at top-8 ran 5% slower than 64 at top-4 at equal size.

Odyssey therefore uses the widest model that fits, with moderately coarse experts and top-2 routing.

---

## 3. Training infrastructure

### 3.1 Hardware and parallelism

| Model | Hardware | Parallelism |
|---|---|---|
| Note, Verse | 2 × B300 (two pods) | Two DiLoCo workers, outer sync every 250 steps through object storage |
| Canto, pretraining | Phase 1: 9 × H100 on three nodes (2 + 3 H100 NVL capped at 310 W, 4 H100 SXM). Phase 2: 8 × H100 on two 4-GPU nodes | Cross-node DiLoCo, hourly rounds. Deltas averaged within a node, then sent as int8 with error feedback; token-weighted outer average |
| Canto, later stages | Long context on 4 × H100 SXM; targeted training on 1 × B300; mid-training on 2 × B300 | DiLoCo for mid-training |
| Saga | 2 × B300 for the main run; 1 × B300 for later stages | DiLoCo, outer sync every 125 steps |
| Odyssey | 2 × B300 to step 16,650; 1 × B300 since | Two-GPU model-parallel stack, then single GPU with optimiser offload |

**Optimisers.** All runs use Muon-family optimisers for weight matrices (Muon or NorMuon) and AdamW for embeddings and router parameters.

**Odyssey's stack:**
- FP8 matrix multiplications through Transformer Engine and DeepGEMM;
- FlashAttention-4;
- fused SwiGLU and cross-entropy kernels;
- optimiser momentum and 3D master weights offloaded to CPU memory, so all 15.1B parameters train on one 275 GB B300.

### 3.2 Lossless continuation

Odyssey moved from a two-GPU to a single-GPU machine mid-run. The converted checkpoint reloads bit-identically. The single-GPU run then replayed ten steps of the original run (16,651–16,660) with:
- identical per-step data hashes;
- per-step loss differences below 2 × 10⁻⁴.

For comparison, the original stack's own run-to-run variation reached 6.6 × 10⁻⁵. Only after this gate did the continuation start.

### 3.3 Throughput and MFU

**Convention.** Training FLOPs per token = 6N + 12 · (heads × head_dim) · Σ (mean attended keys per layer), where:
- N counts all matmul parameters active for a token: attention projections, dense FFN, router, shared expert, top-k experts and output head, but not the embedding lookup;
- mean attended keys = S/2 = 2,048 for a global layer and the window W = 1,024 for a sliding layer.

This is the convention used during Canto's training. Recomputing Canto's four logged MFU figures with it reproduces each one exactly.

**Peaks** (dense BF16): H100 SXM 989, H100 NVL 835, B300 2,250 TFLOP/s. Odyssey runs most GEMMs in FP8 but is reported against the BF16 peak, as is customary; against the FP8 peak its MFU would be about half.

| Model | Training FLOPs per token | Stage (hardware) | Median tok/s per GPU | MFU (6N only) | **MFU** |
|---|--:|---|--:|--:|--:|
| Note | 1.234 G | pretraining (B300) | 530,700 | 24.1% | **29.1%** |
| Verse | 2.188 G | pretraining (B300) | 324,500 | 27.0% | **31.6%** |
| Canto | 5.794 G | phase 1, H100 NVL at 310 W | 31,000 | 19.4% | **21.5%** |
| | | phase 1, H100 SXM | 44,400 | 23.5% | **26.0%** |
| | | phase 2, H100 nodes | 52,400–56,900 | 27.7–30.1% | **30.7–33.3%** |
| | | mid-training (B300) | 124,700 | 29.0% | **32.1%** |
| Saga | 9.122 G | main run (B300) | 99,400–105,200 | 37.0–39.1% | **40.3–42.7%** |
| | | mid-training, final stage (B300) | 117,300 | 43.6% | **47.6%** |
| Odyssey | 12.455 G | two GPUs, production median, steps 1–16,530 | 100,830 | 50.4% | **55.8%** |
| | | one GPU, lossless | 101,600 | 50.8% | **56.2%** |
| | | one GPU, steps 22,500–24,900 | 102,400 | 51.2% | **56.7%** |

All throughputs are medians from the training logs.

**Where the time goes.**
- **Verse (1B), one step of 3.29 s:**
  - matrix multiplications 43% (dense 29%, grouped expert 14%);
  - memory-bound element-wise work 39% (norms, SwiGLU, casts, expert gather/scatter, gradient accumulation);
  - FlashAttention-4 13%; cross-entropy 4.5%.

  At *d* = 1,280 the matrices are too small to saturate the GPU. FP8 GEMMs gave no speed-up at these shapes.
- **Saga, one step:**
  - dense GEMMs 33% (1.57 PFLOP/s achieved);
  - expert grouped GEMMs 23%;
  - FlashAttention-4 7%;
  - memory-bound work 36%.

  The GPU was 99.7% busy. Both GPUs sat at their 1,100 W power limit with SM clocks of 1,177–1,480 MHz against a 2,032 MHz maximum. The power cap, not kernel efficiency, is the main reason long GEMMs reach only 64–68% of peak.
- **Odyssey, one single-GPU step of 41.28 s:**
  - forward 14.77 s, backward 25.28 s, optimiser 1.13 s (PCIe-bound offload), data 0.07 s.

  Summed GPU kernel time equals wall time. A/B tests of the remaining knobs found no further gain (§7.7):
  - larger cross-entropy chunks (+0.15%, within noise);
  - two-CTA attention (−0.8%);
  - FP8 backward recompute (no change);
  - less optimiser offload (out of memory).

**Trend.** MFU rises monotonically with width, from 29% (Note) to 56% (Odyssey), in line with the configuration sweep.

---

## 4. Training runs and token accounting

All counts follow from logged step counts and tokens per step. Each stage contributes to the released checkpoint unless marked otherwise.

| Model | Stage | Tokens | Notes |
|---|---|--:|---|
| **Note** | Pretraining, 20,000 steps × 2,097,152 | 41.94B | Warmup-stable-decay (WSD) schedule, 12.25 h |
| | Mid-training 1 / 2: 1,500 + 1,000 steps | 3.15B + 2.10B | Fresh optimisers; 36–40% pretraining replay |
| | **Total** | **47.19B** | |
| **Verse** | Pretraining, 24,000 steps × 2,097,152 | 50.33B | WSD, decay from step 19,200; peak LR 1.5 × 10⁻³; 25.3 h |
| | Mid-training, 2,000 steps | 4.19B | LR 3 × 10⁻⁴ → 0 |
| | **Total** | **54.53B** | |
| **Canto** | Pretraining to round 84 | 107.8B | Main run stopped at round 82 (about 108.6B) after it stopped improving; continued from round 76 with a second anneal to round 84 |
| | 32K long-context continuation, 64 steps × 1,572,864 | 0.10B | |
| | Long-context anneal, 64 steps (weight-averaged half of the final soup) | 0.10B | |
| | Two targeted training stages | 0.17B | Answer-token loss, about 1% of peak LR |
| | Mid-training, 2,000 steps × 2,097,152 | 4.19B | Released weights = average of steps 1,000 and 2,000 |
| | **Total** | **112.37B** | |
| **Saga** | Main run incl. decay: 1,048,576 × (2 × 39,000 − 2,512) | 79.16B | One worker for the first 2,512 steps, two after |
| | mid39, 1,500 steps | 1.57B | |
| | stable3 continuation, 8,000 steps | 8.39B | |
| | mid41 to step 24,000, 16,000 steps | 16.78B | Released weights = weight average (x24q) |
| | **Total** | **105.89B** | Side branches (anneal, mid40) not in the lineage |
| **Odyssey** | Stable phase to step 24,500, × 4,194,304 | 102.76B | Planned 238,419 steps ≈ 1T tokens: stable to step 202,656, then mid-training and anneal stages at 8K–32K context |

### Compute

| Model | Training FLOPs | GPU-hours | Basis |
|---|--:|---|---|
| Note | 5.8 × 10¹⁹ | 27.5 B300 h | Logged wall time × 2 GPUs |
| Verse | 1.2 × 10²⁰ | 54.7 B300 h | Logged wall time × 2 GPUs; includes two short restarts |
| Canto | 6.5 × 10²⁰ | ≤ about 800 H100 h + about 14 B300 h | H100 figure is an upper bound from phase times; includes pauses |
| Saga | 9.7 × 10²⁰ | about 282 B300 h | Step counts × measured step time; lineage only |
| **Completed four** | **1.8 × 10²¹** | **≈ 380 B300 h + ≤ 800 H100 h** | |
| Odyssey (to step 24,500) | 1.28 × 10²¹ | about 282 B300 h | Training steps of the current lineage only: 2 GPUs to step 16,650 (192 h), then 1 GPU (except 340 steps on 2 GPUs) |
| Odyssey (planned 1T) | 1.25 × 10²² | — | |

---

## 5. Data

### 5.1 Sources and mixtures

The pretraining mixtures combine:
- knowledge-dense English web text, selected by educational-value classifiers and quality scores (FineWeb-Edu, DCLM and Nemotron-CC subsets);
- reference text: Wikipedia, books, scholarly PDFs;
- source code and synthetic code;
- mathematics: web and synthetic;
- Chinese web and encyclopedic text;
- for Odyssey, small shares of formatted instruction-following and conversation data, so that chat and stop tokens are trained in the base model.

Repetition is budgeted per data group: about 1.5 passes for web text, 2.5 for maths and code, 3 for reference text, 4 for conversation data.

### 5.2 Filtering and decontamination

- **Filtering:**
  - document-level quality classifiers;
  - a calibrated version of the Gopher repetition rules (the original rules removed 53–57% of good documents in our audit);
  - targeted removal of junk families: unit converters, gambling SEO, hosting spam, spun text;
  - exact and paragraph-level deduplication.
- **Decontamination.** Every training chunk is scanned against a 13-gram index of 120 evaluation sets, and any document with an evaluation-item hit is dropped. Evaluation and held-out splits are never trained on.
- **Held-out sets.** Frozen held-out BPB sets per data group (150 documents per group in training; 1,000 per group for the small format groups in offline evaluation), plus "fresh" text published after the training data was collected.

### 5.3 Evaluation-format data and disclosure

Small shares of every mixture contain questions in evaluation-like formats, built from the public **training** splits of standard datasets: ARC, SciQ, OpenBookQA, RACE, MedMCQA, GSM8K, MATH and others. This teaches answer formats (letter choice, cloze, short answer), and it inflates the corresponding benchmarks partly through format familiarity. We disclose:

- **Canto's targeted stages** used the training splits of GSM8K, MATH, PIQA and WinoGrande. GSM8K training problems scored about 9 points above the test set in an internal check.
- **Saga's mid-training** contained generated items in BIG-Bench-Hard (BBH) task formats. **We therefore do not report BBH for Saga.**
- **Odyssey's question pool** (scheduled to enter at step 19,000, 0.1% of tokens) is debiased:
  - items answerable from the options or the hypothesis alone were removed until a bag-of-n-grams probe is near chance;
  - labels are exactly balanced;
  - the share of items whose correct option is the longest is held at chance;
  - documents are decontaminated twice.

  In a 92M-parameter proxy at 5% share:
  - BoolQ stayed within the range of the control runs;
  - every held-out BPB group moved by less than 1%;
  - avg8 rose by about 1.5 points.

---

## 6. Evaluation

**Protocol:**
- lm-eval 0.4.13 with full test sets and greedy decoding;
- avg8 is the mean of eight zero-shot tasks: HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ;
- MMLU and MMLU-Pro 5-shot; GSM8K 8-shot chain-of-thought, strict match; HumanEval and MBPP pass@1.

### 6.1 Base models

| Model | Tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | MBPP |
|---|--:|--:|--:|--:|--:|--:|--:|
| Note 0.5B | 47B | 58.44 | 35.66 | 11.79 | 5.00 | 15.24 | 6.80 |
| Verse 1B | 54B | 63.05 | 41.08 | 12.62 | 20.62 | 14.63 | 15.80 |
| Canto 3.3B | 112B | 67.35 | 47.22 | 19.44 | 42.68 | 18.90 | 30.80 |
| **Saga 7B** | 106B | **70.81** | **55.39** | **32.79** | **65.43** | 34.76 | **45.00** |
| Odyssey 15B (in training) | 107B | 68.12 | 46.99 | 21.53 | 47.38 | **37.20** | 42.00 |

The Odyssey row is the weight average of the ten checkpoints from step 21,000 to 25,500 (every 500 steps), at about 10.7% of the planned tokens and before any learning-rate decay. Saga 7B's row is its lm-eval score; an earlier draft quoted a faster internal scorer (70.89 / 55.38 / 32.87).

### 6.2 Saga 7B against public 7B-class base models (same harness)

| Model | Training tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval |
|---|--:|--:|--:|--:|--:|--:|
| Qwen2.5-7B | 18T | 73.40 | 74.28 | 43.43 | 78.85 | 57.32 |
| Llama-3.1-8B | about 15T | 73.76 | 65.08 | 32.06 | 54.97 | 34.76 |
| OLMo-2-7B (1124) | 4T | 74.90 | 62.85 | 30.51 | 63.23 | 14.02 |
| Mistral-7B v0.3 | — | 74.61 | 62.38 | 29.26 | 36.54 | 25.61 |
| **Saga 7B** | **0.106T** | **70.81** | **55.39** | **32.79** | **65.43** | **34.76** |
| IBM moe-7b-1b (MoE, 1.0B active) | — | 70.63 | — | 25.12 | 54.66 | — |
| OLMoE-1B-7B (MoE, 1.3B active) | ≈5.1T | 69.97 | — | 19.27 | 51.33 | — |
| OLMo-7B (0724) | — | 69.75 | 53.56 | 21.51 | 29.11 | 17.07 |
| DeepSeek-LLM-7B base | 2T | 68.21 | 48.00 | 18.29 | 11.68 | 24.39 |
| Llama-2-7B | 2T | 69.71 | 45.82 | 18.12 | 13.50 | 13.41 |

- All rows were scored with the same runner, and the Llama-2-7B control matches its paper.
- Saga trails the multi-trillion-token models on commonsense-heavy avg8 (HellaSwag especially). It matches or exceeds 2–4T-token models on MMLU-Pro, GSM8K and HumanEval.
- Against Llama-2-7B (6.7B dense, 2T tokens, about 8 × 10²² FLOPs), Saga used about 84× less training compute.
- Against OLMoE-1B-7B (1.3B active; 5,033B tokens of pretraining plus an anneal, about 5.1T): +13.5 MMLU-Pro and +14.1 GSM8K with about 2% of the training tokens. Training tokens are not total cost: data work, ablations and failed runs are not counted.
- GSM8K and other benchmarks with training splits in our mixtures partly reflect format familiarity (§5.3).

### 6.3 Held-out bits per byte

BPB scores identical bytes across tokenizers. *main_v2* is about 5,000 held-out documents in four groups, decontaminated against 120 benchmarks. Paloma is the validation split with documents capped at 5,000 bytes, so it is not the official leaderboard metric.

| Model | main_v2 | Code | English | Maths | Chinese | Paloma |
|---|--:|--:|--:|--:|--:|--:|
| Note | 0.940 | 0.796 | 0.875 | 0.547 | 1.542 | 1.174 |
| Verse | 0.833 | 0.668 | 0.825 | 0.500 | 1.340 | 1.101 |
| Canto | 0.742 | 0.557 | 0.767 | 0.397 | 1.246 | 1.035 |
| Saga | 0.684 | 0.530 | 0.698 | 0.371 | 1.137 | 0.962 |

---

## 7. Findings

1. **Router oscillation from a mis-scaled router learning rate.**
   - In Odyssey's first 8,000 steps the first two MoE layers oscillated: layer-1 load coefficient of variation averaged 0.82 with peaks of 2.19, and the busiest expert received 25.8× the mean load.
   - Cause: the router learning rate was fixed at 0.1× the main rate without weight decay, so router weight norms never grew. Meanwhile the load-balancing bias moved by a fixed 3 × 10⁻³ per step, larger than typical score gaps (about 10⁻³).
   - Fix, applied at step 9,000: proportional bias updates (gain 10⁻³) and a 0.3× router learning rate. Peak coefficient of variation fell from 1.7 to 0.15, and evaluations improved at the next checkpoint.
   - The share of early-layer tokens whose second and third expert scores tie within 10⁻³ fell from about 57% (step 7,000) to 22% (step 18,000). Near-ties of this kind are what make train-time and inference-time routing disagree.
2. **Checkpoint averaging is close to free improvement.**
   - Odyssey: averaging steps 17,000, 17,500 and 18,000 against step 18,000 alone gives avg8 64.89 vs 64.32, MMLU 42.01 vs 40.53, GSM8K 37.00 vs 33.51, HumanEval 29.88 vs 26.83.
   - Every released Epode checkpoint is a weight average.
3. **Keep large batches.** A 1M-token batch at the same learning rate trailed the 4M-token batch, with a loss gap growing from 0.005 to 0.037 over the comparison.
4. **MoE beats dense at equal compute.** Verse (MoE, 0.31B active, 54B tokens) and a 1B dense probe of similar training compute differed by 7.5 avg8 points in Verse's favour. Held-out BPB favoured the dense probe (0.736 vs 0.833). BPB and benchmark scores can diverge sharply with the data mixture.
5. **English commonsense benchmarks depend on English educational text.** Raising FineWeb-Edu to 31% of a 1B probe's mixture added 1.85 avg8 and 4.7 ARC-Easy within 1,000 steps.
6. **Evaluation-format data has a cost profile.** A 5% share of format data:
   - removed multiple-choice formatting from chat outputs;
   - cut English repetition loops from 15% to 5%;
   - raised BoolQ from 48 to 60;
   - did not teach the binding between letters and option content (an identification probe stayed at chance).

   Without a balanced BoolQ training set, yes/no priors drift and BoolQ falls by 11–16 points.
7. **Small models are memory-bound, large ones power-bound.** Below *d* ≈ 1,500, element-wise and routing work dominate the step and FP8 brings nothing. At *d* ≥ 2,048 the B300's 1,100 W limit, not kernel quality, caps GEMM throughput.

---

## 8. Odyssey 15B: status

**Configuration.** Odyssey trains with:
- 4M-token batches at 4,096 context;
- peak LR 4 × 10⁻⁴ with 2,000 warmup steps;
- a WSD schedule with a 35,763-step decay;
- 238,419 planned steps (about 1T tokens), followed by mid-training at 8K–16K context and an anneal at 16K–32K context.

**Progress.** As of step 24,500 (102.8B tokens):
- training loss is about 1.835 (250-step means) and still falling slowly; gradient norm stays at 0.029–0.030 with no spikes;
- held-out BPB (mean of ten groups) fell from 0.6969 at step 20,500 to 0.6903 at step 24,500, with every group improving;
- at step 22,500 the data switched to a copy with placeholder artefacts removed from 126 Chinese parts (same rows and order); BPB then fell slightly faster (−0.0021 per 1,000 steps against −0.0015 before);
- routing is stable: no dead expert at any point, per-batch expert load between 0.73× and 1.34× of the mean, router coefficient of variation about 0.105. The residual-stream RMS grows steadily (27.7 at step 14,000, 49.5 at step 24,500, about 2 per 1,000 steps, not accelerating); it does not affect BF16 training but matters for later quantisation.

**Latest scores** (ten-checkpoint average, steps 21,000–25,500), beyond §6.1:
- CMMLU 44.03 (0-shot), MMLU cloze 42.17, CMMLU cloze 44.22; MMLU-Pro 21.53; BBH chain-of-thought 33.4.

From the eight-checkpoint average (steps 21,000–24,500):
- EpodeCode, all 400 problems: easy 50, medium 34, hard 9, very hard 3, total 24.0 (Saga 7B: 43 / 35 / 2 / 0, total 20.0).
- IFEval as a base model (raw instruction, no chat format): 20.9 prompt-level strict and 30.5 instruction-level strict (Saga 7B base: about 8.5 and 17.5).
- GPQA stays near chance for both Odyssey and Saga (main 0-shot 26.8 and 28.1).

Against Saga 7B, the ten-checkpoint average trails on avg8 by 2.69 points; BoolQ (−7.4) and HellaSwag (−6.9) account for about two-thirds of the gap, while ARC-Challenge is already ahead. HumanEval is now ahead (37.2 against 34.8).

**Checkpoint averages keep improving with more checkpoints.** Averages over 4, 5, 6, 7 and 8 consecutive checkpoints (every 500 steps, ending at the newest) rose almost monotonically: avg8 67.29 → 67.57 → 67.91 → 68.16 → 68.26 and MMLU-Pro 20.31 → 20.28 → 20.41 → 20.73 → 21.14. At 9 and 10 checkpoints avg8 levels off (68.15, 68.12) while MMLU-Pro (21.31, 21.53), MMLU, GSM8K and HumanEval keep rising.

Final results and same-harness comparisons with OLMoE-1B-7B and other MoE models will be added when the run ends.

---

## 9. Limitations

**Scope**
- Single-author, small-budget work. Most design choices were validated by short ablations or 92M-parameter proxies, not by full-scale ablations.
- Benchmarks with training splits in our mixtures partly measure format familiarity.
- Evaluation noise between adjacent checkpoints is ±1–2 points. We report averages of checkpoints where possible.

**Accounting uncertainties**
- **Canto's H100 hours** are an upper bound from phase boundaries.
- **Saga's main-run GPU-hours** are derived from measured step time, because the per-worker logs of that stage were on volatile storage.
- **B300 peak.** We use 2,250 TFLOP/s BF16 dense for B300. If the vendor figure differs, all B300 MFU values scale proportionally.

**Weights.** Core-family weights are not yet public. This report will link the released checkpoints and evaluation artefacts.

---

## Appendix A. Reconciliation with earlier MFU figures

Earlier project documents reported MFU under different conventions. Under the convention of §3.3:

| Model | Earlier figure | Earlier convention | This report |
|---|---|---|---|
| Saga | 37.9% (profile, 10.19 × 10⁴ tok/s) | 6N only; attention not counted | 41.3% |
| Saga | 40.6% / 41.4% (per worker, training) | 6N + attention with sliding layers at W/2 = 512 keys | 41.7% / 42.5% |
| Saga | 50.1% (launch benchmark, forward + backward only) | same as above | 51.4% |
| Verse | "about 27% (6N)" | 6N only | 31.0–32.3% |
| Canto | 21.5%, 26.0%, 23.7%, 30.7%, 33.3% | identical to this report | identical |
| Odyssey | 1.26 PFLOP/s at 12.40 GFLOP/token | 7 global layers, sliding layers at 896 keys | 55.8–56.2% (0.2 points apart) |

Counting sliding layers at the exact causal mean W − W²/2S = 896 keys instead of W lowers FLOPs per token by 0.7–1.4%, and MFU by 0.2–0.8 points.

## Appendix B. Sources

Every number above is traceable to a project file or training log; the full source table is kept with the project records. Primary sources:
- training logs for Note (`v13.log`), its mid-training (`mid14*.log`), Verse (`v14_1b.log`, `mid15.log`), Canto mid-training (`runs14/e06mid16x2/log.jsonl`) and Saga's later stages (`mid39.log`, `stable3.log`, `mid41.log`): all from the 2026-11-28 metadata archive;
- the Canto cluster's engineering log (keyframe-dailies, issues 29–47);
- `v12/tests/test_token_accounting.py` for Saga's token lineage;
- the Odyssey training logs on the training and evaluation machines.
