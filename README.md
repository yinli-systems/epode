<div align="center">

# Epode

**Sparse mixture-of-experts language models, trained from scratch on a small compute budget.**

[![Code license: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Weights license: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](MODEL_LICENSE.md)
![Models: 0.5B to 15B](https://img.shields.io/badge/models-0.5B%20%E2%86%92%2015B-orange.svg)
![Architecture: MoE](https://img.shields.io/badge/architecture-sparse%20MoE-purple.svg)

</div>

Epode is a family of decoder-only language models built end to end in one repository: data pipeline, decontamination,
tokenizer, training stack, kernels, evaluation harness and release tooling. It is a final-year project at the School of
Computer Science, University of Birmingham.

- **Released base models** — Note 0.5B · Verse 1B · Canto 3.3B · Saga 7B, each trained on 47B to 112B tokens
- **In training** — Odyssey 15B: 15.1B total / 1.87B active parameters, planned for 1T tokens, on NVIDIA B300 GPUs
- **Architecture** — sigmoid-routed experts with a shared expert, sliding-window + global attention, logit soft-cap
- **Evaluation** — lm-eval 0.4.13 on full test sets with greedy decoding; training data decontaminated with a 13-gram index
- **Technical report** — [Epode Technical Report (PDF)](docs/Epode_Technical_Report.pdf): architecture, training stack, MFU and
  token accounting, data, evaluation and findings
- **Weights** — not public yet; for research access, open an issue in this repository

## Results

| Model | Params (total / active) | Tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | MBPP |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Note 0.5B | 0.49B / 0.17B | 47B | 58.44 | 35.66 | 11.79 | 5.00 | 15.24 | 6.80 |
| Verse 1B | 1.12B / 0.31B | 54B | 63.05 | 41.08 | 12.62 | 20.62 | 14.63 | 15.80 |
| Canto 3.3B | 3.30B / 0.87B | 112B | 67.35 | 47.22 | 19.44 | 42.68 | 18.90 | 30.80 |
| **Saga 7B** | 6.93B / 1.39B | 106B | **70.81** | **55.39** | **32.79** | **65.43** | **34.76** | **45.00** |
| Odyssey 15B *(in training)* | 15.1B / 1.87B | 103B | 68.26 | 46.60 | 21.14 | 46.32 | **34.76** | 41.80 |

<sub>**avg8**: mean of eight 0-shot tasks (HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ).
MMLU 5-shot; GSM8K 8-shot chain-of-thought, strict match; HumanEval and MBPP pass@1. Saga 7B is its final weight average.
Every row is lm-eval 0.4.13 (Saga 7B was earlier listed with a faster internal scorer; these are its lm-eval scores). Odyssey 15B uses
the same lm-eval tasks through the project harness ([`flag_eval.py`](odyssey/evaluation/harness/flag_eval.py)), which computes each
multiple-choice context once ([`fast_ll.py`](odyssey/evaluation/harness/fast_ll.py)) and matched the stock path within noise.
The Odyssey 15B row is the weight average of the eight checkpoints from step 21,000 to 24,500 (every 500 steps) —
a snapshot of a run about 10.3% through pretraining, before any learning-rate decay. Bold = best in the column.</sub>

![Epode base models across benchmark tasks](assets/epode_base_benchmarks.svg)

## Training loss

![Training loss of every Epode model against tokens trained](assets/family_loss.svg)

Per-token training loss against tokens trained. Steps in a curve are data-mix changes between phases (decay,
mid-training); Canto 3.3B shows its mid-training only. The models use different tokenizers (Note / Verse 49k,
Saga / Odyssey 65k, Canto `cl100k_base`), so the curves compare how each run progressed, not loss values across models.

## Compute efficiency

Saga 7B against public base models, all scored with the same lm-eval 0.4.13 settings
([`results/data/bench26_7b.json`](results/data/bench26_7b.json)):

| Model | Active params | Training tokens | avg8 | MMLU-Pro | GSM8K |
|---|--:|--:|--:|--:|--:|
| Qwen3-8B-Base | 8.2B | 36T | 73.42 | 47.40 | 82.41 |
| Qwen2.5-7B | 7.6B | 18T | 73.40 | 43.43 | 78.85 |
| Llama-3.1-8B | 8.0B | 15T | 73.76 | 32.06 | 54.97 |
| OLMo-2-7B | 7.3B | 4T | 74.90 | 30.51 | 63.23 |
| **Saga 7B** | **1.39B** | **0.106T** | **70.81** | **32.79** | **65.43** |
| IBM moe-7b-1b | 1.0B | — | 70.63 | 25.12 | 54.66 |
| OLMoE-1B-7B | 1.3B | ≈5.1T | 69.97 | 19.27 | 51.33 |
| Llama-2-7B | 6.7B | 2T | 69.71 | 18.12 | 13.50 |
| DeepSeek-LLM-7B | 6.9B | 2T | 68.21 | 18.29 | 11.68 |

Against OLMoE-1B-7B, the open MoE closest in active size, Saga scores +13.5 MMLU-Pro and +14.1 GSM8K with about 2% of its
training tokens (0.106T against about 5.1T: 5,033B of pretraining plus an anneal).

<sub>Caveats: training tokens are not the whole cost (data work, failed runs and ablations are not counted); our mixtures contain
small shares of public benchmark *training* splits, so GSM8K and similar tasks partly measure format familiarity (report §5.3);
the Qwen models remain well ahead on knowledge and reasoning. "—" = budget not stated by the authors.</sub>

## Training efficiency

| Model | Hardware | Tokens per second per GPU | MFU | GPU-hours | Training FLOPs |
|---|---|--:|--:|--:|--:|
| Note 0.5B | 2 × B300 | 530,700 | 29.1% | 27.5 B300 h | 5.8 × 10¹⁹ |
| Verse 1B | 2 × B300 | 324,500 | 31.6% | 54.7 B300 h | 1.2 × 10²⁰ |
| Canto 3.3B | 8–9 × H100, later B300 | 31,000–56,900 (H100) | 21.5–33.3% | ≤ 800 H100 h + 14 B300 h | 6.5 × 10²⁰ |
| Saga 7B | 2 × B300 | 99,400–105,200 | 40.3–42.7% | 282 B300 h | 9.7 × 10²⁰ |
| Odyssey 15B, to 103B tokens | 2 × B300, then 1 × B300 | 100,800–102,400 | 55.8–56.7% | 282 B300 h | 1.3 × 10²¹ |

<sub>MFU = training FLOPs per token (6 × active parameters + attention) × measured tokens per second ÷ dense BF16 peak (B300
2,250, H100 SXM 989, H100 NVL 835 TFLOP/s); Odyssey runs most matrix multiplications in FP8 but is reported against the BF16
peak. Throughputs are medians from the training logs; GPU-hours are logged wall time (Note, Verse) or training steps × measured
step time (Saga, Odyssey); Canto's H100 hours are an upper bound. Derivations: report §3.3 and §4.</sub>

## Architecture

| | Note · Verse · Canto · Saga | Odyssey 15B |
|---|---|---|
| Blocks | Sparse MoE: sigmoid-routed experts + one shared expert | 26 layers (2 dense, 24 MoE), width 3,072 |
| Experts | 44–64 routed experts per layer, top-4 (Canto top-8) | 80 routed experts, top-2, expert width 768 |
| Attention | Sliding-window layers interleaved with global layers | Window 1,024, one global layer in four, 24 query / 4 KV heads, q/k RMSNorm |
| Output | Logit soft-cap | Logit soft-cap 30 |
| Optimiser | — | NorMuon for matrices, AdamW for embeddings and routers; 4M tokens per step, context 4,096 |

## Repository layout

```
epode/
├── odyssey/                Odyssey 15B
│   ├── configs/            model and training configurations
│   ├── data/               data pipeline: sourcing, filtering, deduplication, decontamination, mixing
│   ├── tokenizer/          tokenizer construction and comparison
│   ├── training/           training stack, kernels, run checks and mix switches
│   ├── evaluation/         evaluation harness and benchmarks (incl. EpodeCode, UEval)
│   └── experiments/        ablations: architecture search, dense 1B, layer redundancy, expert transplant, …
├── saga/                   Saga 7B
│   ├── pretraining/        pretraining phases, evaluation, weight averaging and export
│   └── posttraining/       chat, code, pruning and dense-distillation experiments
├── small_models/           Note 0.5B, Verse 1B, Canto 3.3B
│   ├── pretraining/        data builds, training, evaluation and charts
│   └── posttraining/       post-training and its evaluation
├── release/                model cards, Hugging Face export and release checks
├── docs/                   technical report (PDF and Markdown source)
├── results/                charts and the data behind them
├── research/               benchmark-gain predictor, long-context self-extend
├── tools/                  serving and auditing utilities
├── tests/                  CPU tests
└── assets/                 figures used in this README
```

## Getting started

### Reading the code

| What | Where |
|---|---|
| Model (Hugging Face `trust_remote_code` implementation) | [`release/epode_hf/modeling_epode.py`](release/epode_hf/modeling_epode.py) |
| Odyssey model and stage configurations | [`odyssey/configs/`](odyssey/configs) |
| Training loop: gradient accumulation, checkpointing | [`odyssey/training/stack/code_owner/train_owner_generic.py`](odyssey/training/stack/code_owner/train_owner_generic.py) |
| MoE top-k routing, expert grouping and index kernels (Triton) | [`odyssey/training/stack/deepopt/code_owner/deepopt_route.py`](odyssey/training/stack/deepopt/code_owner/deepopt_route.py) |
| Single-GPU 15B run: launch script, entry, eval export | [`odyssey/training/single_gpu/`](odyssey/training/single_gpu) |
| Router load-balancing fix | [`odyssey/training/router_bias_entry/`](odyssey/training/router_bias_entry) |
| Decontamination (13-gram index) | [`odyssey/data/curation/scripts/epode/decontam.py`](odyssey/data/curation/scripts/epode/decontam.py) |
| Evaluation harness and per-checkpoint evaluation | [`odyssey/evaluation/harness/`](odyssey/evaluation/harness) (`flag_eval.py`, `run_step_eval.sh`, `lm_tasks/`) |
| Own benchmarks: EpodeCode (400 problems), UEval (8,160 items) | [`odyssey/evaluation/epodecode/`](odyssey/evaluation/epodecode), [`odyssey/evaluation/ueval/`](odyssey/evaluation/ueval) |

Much of the rest of the tree is a record of experiments (ablations, one-off checks, earlier stacks); it is kept so that every
reported number can be traced, and is being sorted into stable code and archive step by step.

### Environment

| | Python | PyTorch | Other |
|---|---|---|---|
| Evaluation | 3.12 | 2.10 (CUDA 13.0) | transformers 4.57.1, lm-eval 0.4.13 |
| Odyssey training | 3.12 | 2.14 (CUDA 13.0) | Transformer Engine 2.21, NVIDIA B300 |

### Reproducing the evaluation

With a checkpoint in Hugging Face format (weights are available on request, see above):

```bash
pip install "lm-eval==0.4.13" "transformers==4.57.1" torch
M="pretrained=PATH_TO_CHECKPOINT,trust_remote_code=True,dtype=bfloat16"
lm_eval --model hf --model_args $M --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq --num_fewshot 0 --batch_size auto
lm_eval --model hf --model_args $M --tasks mmlu --num_fewshot 5 --batch_size auto
lm_eval --model hf --model_args $M --tasks gsm8k_cot --num_fewshot 8 --batch_size auto      # strict-match
HF_ALLOW_CODE_EVAL=1 lm_eval --model hf --model_args $M --tasks humaneval --confirm_run_unsafe_code --batch_size 16
HF_ALLOW_CODE_EVAL=1 lm_eval --model hf --model_args $M --include_path odyssey/evaluation/harness/lm_tasks \
  --tasks mbpp_lf --num_fewshot 3 --confirm_run_unsafe_code --batch_size 16
```

avg8 uses `acc_norm` except WinoGrande and BoolQ (`acc`). Our own task configurations (MBPP 3-shot, MMLU-Pro, CMMLU cloze,
EpodeCode and others) are in [`odyssey/evaluation/harness/lm_tasks/`](odyssey/evaluation/harness/lm_tasks).

### Tests

The CPU test suite runs without a GPU:

```bash
python -m pip install torch pytest
python -m pytest -q tests
```

Most training and evaluation scripts were written for specific GPU servers and record the exact commands, paths and
settings that produced each result; read them as a precise record of what was run.

## Citation

```bibtex
@misc{li2026epode,
  title  = {Epode: Sparse Mixture-of-Experts Language Models Trained from Scratch},
  author = {Li, Yin},
  year   = {2026},
  url    = {https://github.com/yinli-systems/epode}
}
```

## License

- **Code** — Apache License 2.0 ([`LICENSE`](LICENSE)).
- **Model weights** — CC BY-NC 4.0, non-commercial use only, because some training data carries non-commercial terms
  ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)).
