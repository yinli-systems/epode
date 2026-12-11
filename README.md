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

## Results

| Model | Params (total / active) | Tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | MBPP |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Note 0.5B | 0.49B / 0.17B | 47B | 58.44 | 35.66 | 11.79 | 5.00 | 15.24 | 6.80 |
| Verse 1B | 1.12B / 0.31B | 54B | 63.05 | 41.08 | 12.62 | 20.62 | 14.63 | 15.80 |
| Canto 3.3B | 3.30B / 0.87B | 112B | 67.35 | 47.22 | 19.44 | 42.68 | 18.90 | 30.80 |
| **Saga 7B** | 6.93B / 1.39B | 106B | **70.89** | **55.38** | **32.87** | **65.35** | **34.76** | **44.60** |
| Odyssey 15B *(in training)* | 15.1B / 1.87B | 103B | 68.26 | 46.60 | 21.14 | 46.32 | **34.76** | 41.80 |

<sub>**avg8**: mean of eight 0-shot tasks (HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ).
MMLU 5-shot; GSM8K 8-shot chain-of-thought, strict match; HumanEval and MBPP pass@1. Saga 7B is its final weight average.
The Odyssey 15B row is the weight average of the eight checkpoints from step 21,000 to 24,500 (every 500 steps) —
a snapshot of a run about 10.3% through pretraining, before any learning-rate decay. Bold = best in the column.</sub>

![Epode base models across benchmark tasks](assets/epode_base_benchmarks.svg)

## Training loss

![Training loss of every Epode model against tokens trained](assets/family_loss.svg)

Per-token training loss against tokens trained. Steps in a curve are data-mix changes between phases (decay,
mid-training); Canto 3.3B shows its mid-training only. The models use different tokenizers (Note / Verse 49k,
Saga / Odyssey 65k, Canto `cl100k_base`), so the curves compare how each run progressed, not loss values across models.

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
├── results/                charts and the data behind them
├── research/               benchmark-gain predictor, long-context self-extend
├── tools/                  serving and auditing utilities
├── tests/                  CPU tests
└── assets/                 figures used in this README
```

## Getting started

The model code for the released checkpoints is in [`release/epode_hf`](release/epode_hf) (a Hugging Face
`trust_remote_code` implementation). The CPU test suite runs without a GPU:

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
