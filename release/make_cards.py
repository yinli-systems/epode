"""Model cards (README.md) of the Epode Hugging Face repos, from measured files only:
  release/data/rel_rows.json      lm-eval 0.4.13 scores of the release folders (collect_rel.py)
  release/data/ceval_rotation.json, release/data/he_overlap_note.json, release/data/parity.txt
  results/data/bench26_7b.json    Saga v2-preview (saga_latest), same lm-eval suite
Verse / Canto rows that were not re-run from the release folders (MMLU, MMLU-Pro, GSM8K, code, C-Eval, ...) are the
suite_small.sh scores of the same weights and tokenization (reports/chat_small_plan.md, section 2); Note is all release-folder runs.
usage: python release/make_cards.py   -> release/cards/<repo>/README.md"""
import json, os

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H)
D = lambda f: json.load(open(os.path.join(H, 'data', f)))
rel = D('rel_rows.json'); rot = D('ceval_rotation.json'); heo = D('he_overlap_note.json')
saga = json.load(open(os.path.join(R, 'reports', 'data', 'bench26_7b.json')))['saga_latest']
SUITE = {   # suite_small.sh, lm-eval 0.4.13 (reports/chat_small_plan.md section 2)
    'verse': dict(avg8=62.97, mmlu_5shot=41.08, mmlu_pro_5shot=12.62, gsm8k_8shot_cot=20.62, humaneval=14.63, humaneval_plus=12.20,
                  mbpp=15.80, mbpp_plus=24.60),
    'canto': dict(avg8=67.43, mmlu_5shot=47.22, mmlu_pro_5shot=19.44, gsm8k_8shot_cot=42.68, humaneval=18.90, humaneval_plus=17.07,
                  mbpp=30.80, mbpp_plus=47.62, ceval=36.40, cmmlu=35.30, bbh=32.58, math=21.96),
}
A8 = [('hellaswag', 'HellaSwag'), ('arc_challenge', 'ARC-Challenge'), ('arc_easy', 'ARC-Easy'), ('piqa', 'PIQA'),
      ('winogrande', 'WinoGrande'), ('boolq', 'BoolQ'), ('openbookqa', 'OpenBookQA'), ('sciq', 'SciQ')]
MAIN = [('mmlu_5shot', 'MMLU (5-shot, 14,042 questions)'), ('mmlu_pro_5shot', 'MMLU-Pro (5-shot, 12,032)'),
        ('gsm8k_8shot_cot', 'GSM8K (8-shot CoT, strict match, 1,319)'), ('humaneval', 'HumanEval (0-shot, pass@1)'),
        ('humaneval_plus', 'HumanEval+ (0-shot, pass@1)'), ('mbpp', 'MBPP (3-shot, pass@1, 500)'),
        ('mbpp_plus', 'MBPP+ (pass@1, 378, base tests) ¹')]


def bosnote(m):
    """avg8 re-run from the release folder, without and with the BOS token, as a check of the released files."""
    nb, b = rel.get(m, {}).get('avg8'), rel.get(m + '_bos', {}).get('avg8')
    if nb is None:
        return ''
    t = f'avg8 re-run from the files in this repository: {nb:.2f}'
    if b is not None:
        t += (f'; with the BOS token that the tokenizer adds by default (the training format: every document starts with '
              f'it), {b:.2f}')
    return t + '. The other rows are the same weights scored before the release export, with the same settings.'


def row(m):
    r = dict(SUITE.get(m, {})); r.update(rel.get(m, {}))
    return r


NOTE, VERSE, CANTO = row('note'), row('verse'), row('canto')
f2 = lambda v: '—' if v is None else f'{v:.2f}'
URL = 'https://huggingface.co/Epode/'
FAMILY = [('Note 0.5B', 'Note-0.5B-Base', '0.49B / 0.17B', '47B', '49k BPE', NOTE),
          ('Verse 1B', 'Verse-1B-Base', '1.12B / 0.31B', '54B', '49k BPE', VERSE),
          ('Canto 3.3B', 'Canto-3.3B-Base', '3.30B / 0.87B', '112B', 'cl100k', CANTO),
          ('Saga 7B', None, '6.93B / 1.39B', '95B', '65k BPE', saga)]
SAGA_KEYS = dict(mmlu_5shot='mmlu', mmlu_pro_5shot='mmlu_pro', gsm8k_8shot_cot='gsm8k', humaneval='humaneval', humaneval_plus='humaneval_plus',
                 mbpp='mbpp', mbpp_plus='mbpp_plus', avg8='avg8')


def family(me):
    out = ['| Model | Parameters (total / active) | Training tokens | Tokenizer | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | HumanEval+ | MBPP | MBPP+ ¹ |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, repo, p, t, tk, r in FAMILY:
        g = (lambda k: r.get(SAGA_KEYS[k])) if repo is None else r.get
        label = (f'**{name}** (this model)' if repo == me else f'[{name}]({URL}{repo})') if repo else f'{name} (preview, not yet released ²)'
        out.append(f'| {label} | {p} | {t} | {tk} | ' + ' | '.join(f2(g(k)) for k in
                   ('avg8', 'mmlu_5shot', 'mmlu_pro_5shot', 'gsm8k_8shot_cot', 'humaneval', 'humaneval_plus', 'mbpp', 'mbpp_plus')) + ' |')
    return '\n'.join(out)


FOOT = ('¹ MBPP is the original 500-problem test set; MBPP+ is EvalPlus\'s 378 cleaned problems, scored by lm-eval 0.4.13 with '
        'the base tests only, so MBPP+ can be higher than MBPP. ² Saga 7B is still training; the row is its newest scored weight '
        'average (Saga v2-preview), with the same harness. Its weights will be released here when the run ends.')
HARNESS = ('All scores: [lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13, the same settings for '
           'every model in the family and for the public models we compare with: avg8 = mean of HellaSwag, ARC-Challenge, '
           'ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA and SciQ (0-shot, acc_norm; WinoGrande and BoolQ acc); full test '
           'sets; for the Epode models no BOS token is added (lm-eval with add_bos_token=False, as in every Saga evaluation; '
           'public models use their own tokenizers\' defaults); greedy decoding; seed 1234.')


def yaml(lang_zh=True):
    return '\n'.join(['---', 'license: cc-by-nc-4.0', 'library_name: transformers', 'pipeline_tag: text-generation', 'language:', '- en',
                      '- zh', 'tags:', '- epode', '- epode-moe', '- mixture-of-experts', '- moe', '- base-model', '- safetensors',
                      '- custom_code', '- research', '---', ''])


def quick(repo, note=''):
    return f'''## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Epode/{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")
inputs = tok("The capital of France is", return_tensors="pt").to(model.device)   # the tokenizer prepends the end-of-text token
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

`trust_remote_code=True` loads `modeling_epode.py` from this repository (one file shared by the whole family). Attention
runs on PyTorch SDPA, so no FlashAttention is needed; on CUDA with Triton installed, fused Triton kernels are used where
they apply, otherwise the plain PyTorch paths (same results; a CPU works too, slowly). Tested with PyTorch 2.10 and
transformers 4.57.1. Norms, the router and the balancing biases stay in fp32 when the model is loaded in bf16, as in
training and evaluation. Documents start with the end-of-text token: the tokenizer adds it (pass `add_special_tokens=False`
to skip it).{note}
'''


LIMITS = '''## Limitations and license

- **Base model.** No instruction tuning, preference tuning, RLHF or safety tuning. It continues text; it does not follow
  chat instructions reliably, and it can produce false, biased or unsafe text. It has not been evaluated for any
  deployment.
- Greedy generation can loop, and after answering a question the model often continues with a new question in the same
  format (a side effect of question-format training data).
- Text only. Context length 4,096 tokens.
- **License: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** for the weights (non-commercial research
  use). The training data includes datasets under non-commercial licenses and data generated by other language models. The
  modeling code in this repository is Apache-2.0.
'''


def cite(): return '''## Citation

```bibtex
@misc{epode2026,
  title        = {Epode: Compute-Efficient Pretraining and Hardware-Aware Inference for Sparse Mixture-of-Experts Language Models},
  author       = {Li, Yin},
  year         = {2026},
  note         = {Final-year project, School of Computer Science, University of Birmingham},
  howpublished = {\\url{https://huggingface.co/Epode}}
}
```

Training, evaluation and decontamination code: the companion Epode repository (to be made public with the project
report). All models of the family: the [Epode MoE Base collection](https://huggingface.co/Epode).
'''


def evaltab(r, extra=()):
    out = ['| Benchmark | Score |', '|---|---:|', f'| **avg8** | **{f2(r.get("avg8"))}** |']
    out += [f'| {n} | {f2(r.get(k))} |' for k, n in A8]
    out += [f'| {n} | {f2(r.get(k))} |' for k, n in MAIN]
    out += [f'| {n} | {f2(v)} |' for n, v in extra]
    return '\n'.join(out)


def head(title, me, intro):
    return (yaml() + f'\n# {title}\n\n{intro}\n\n## The Epode family\n\n'
            'Four sparse mixture-of-experts base models trained from scratch, each on 47B to 112B tokens.\n\n'
            + family(me) + '\n\n' + FOOT + '\n\n')


def arch(rows):
    return '\n'.join(['| | |', '|---|---|'] + [f'| {a} | {b} |' for a, b in rows])


def write(repo, text):
    os.makedirs(os.path.join(H, 'cards', repo), exist_ok=True)
    open(os.path.join(H, 'cards', repo, 'README.md'), 'w').write(text); print('CARD', repo, len(text))


# ------------------------------------------------------------------ Note
write('Note-0.5B-Base', head('Epode Note 0.5B (Note-0.5B-Base)', 'Note-0.5B-Base',
      'The smallest Epode model: a 0.49B-parameter sparse mixture-of-experts language model with 0.17B parameters active per '
      'token, pretrained from scratch on 41.9B tokens and mid-trained on 5.2B more (47.2B in total). It is a **base model**.')
      + quick('Note-0.5B-Base') + '''
## Architecture

''' + arch([('Total / active parameters', '0.49B / 0.17B per token'),
            ('Layers, width', '14 layers, d_model 1024; 8 query heads, 2 key-value heads (GQA), head dim 128'),
            ('MoE', 'first layer dense (SwiGLU FFN 2048); then 46 routed experts (FFN 192), top-4, sigmoid router, plus one shared expert (FFN 768)'),
            ('Attention', 'sliding window 1024; a global layer every 4th layer and the last; RoPE base 1e5; per-head q/k RMSNorm; sigmoid output gate; value residual from layer 0'),
            ('Output', 'final RMSNorm, logit soft-cap 30, head tied to the embedding (input scaled by sqrt(d_model))'),
            ('Context', '4,096 tokens'), ('Tokenizer', '49,152-token byte-level BPE (trained for the family); end-of-text id 0'),
            ('Weights', 'safetensors: 2-D weights bf16; norms, router, value-residual weights and balancing biases fp32')]) + f'''

## Evaluation

![Epode Note against public base models of the same size tier](assets/bars_note.png)

Every bar comes from the same harness; the models compared have the same total size and are listed with their active parameters per token.

{HARNESS}

{evaltab(NOTE)}

<details><summary>Training-time quick checks (earlier internal harness, not comparable)</summary>

During training the model was checked with a fast internal harness on samples: MMLU zero-shot in the letter format on a
fixed 2,000-question sample, GSM8K on 400 problems, MBPP on 200, HumanEval with the raw prompts. On that harness the final
model scored avg8 59.04, MMLU 36.50, GSM8K 13.0, MBPP 12.5 and HumanEval 16.46 (end of pretraining: avg8 53.61, MMLU
26.45, GSM8K 9.0, MBPP 4.5). These numbers are kept for the training record only; the table above is the reference.
</details>

## Training

- **Pretraining:** 20,000 steps of about 2.1M tokens (41.9B tokens) on two NVIDIA B300 GPUs trained as two DiLoCo
  workers (local optimiser steps, outer synchronisation every 250 steps), warmup-stable-decay schedule. Data:
  knowledge-dense English web and reference text (FineWeb-Edu, DCLM, Wikipedia, olmOCR scholarly PDFs), code, maths,
  Chinese educational web, and question-format data.
- **Mid-training, stage 1:** 1,500 steps (3.1B tokens) from the end of pretraining, fresh optimisers, LR warmup over 100
  steps then linear decay to 0.
- **Mid-training, stage 2:** 1,000 steps (2.1B tokens) with the same schedule; the released weights are its last step.
- **Mid-training data** (stage 2): about 36% replay of pretraining sources (Wikipedia, scholarly PDFs, FineWeb-Edu,
  DCLM, Chinese educational web, FineMath, SwallowCode and other code); question-format knowledge (academic
  multiple-choice questions from nvidia/OpenScience and Dolmino Reddit flashcards, rewritten into MMLU letter and cloze
  templates); benchmark *train / dev* splits written in the evaluation templates (MMLU dev, validation and auxiliary
  train, ARC, PIQA, HellaSwag, WinoGrande, BoolQ, SciQ, C-Eval dev, CMMLU, GSM8K train, MBPP train and validation); task and
  instruction text from the Dolmino mix (FLAN, Tülu 3 SFT as plain text, general and maths reasoning traces, TinyMath,
  Nemotron-CC synthetic QA, Wikipedia reading comprehension); and Python functions with docstrings (test-passing solutions
  from nvidia/OpenCodeInstruct, CC-BY-4.0, and seed functions from bigcode/self-oss-instruct-sc2-exec-filter-50k, ODC-BY).
  About 26% of stage-2 tokens are items in an evaluation format.

## Decontamination

- Every training document or item was checked against a 13-gram index of all evaluation sets (word 13-grams after
  lower-casing) and dropped on any match. Benchmark items were checked on their own body (question, options, answer) so
  that the shared template header did not hide them. The test and validation splits used for scoring were never read.
- **HumanEval:** the code-function set ({heo["documents"]:,} functions, {heo["tokens"] / 1e6:.1f}M tokens as trained) was
  checked again against the 164 HumanEval problems (prompt + canonical solution): **{heo["docs_with_shared_13gram"]}**
  training functions share a 13-gram with any problem, so **{heo["humaneval_problems_touched"]} of 164** problems are touched.
  Positive control: the HumanEval texts themselves, run through the same check, are caught {heo["positive_control_caught"]} of 164 times.

## Files

- `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`,
  `configuration_epode.py`, `modeling_epode.py`: the released model.
- Branch [`archive-original`]({URL}Note-0.5B-Base/tree/archive-original): the previous contents of this repository
  (an earlier, weaker run of this size, `step_005000.pt`, `step_005500.pt`, `resume/`, `kf12_cfg.json`, the internal
  training and evaluation scripts in `code/`), kept for reference.

''' + LIMITS + '\n' + cite())

# ------------------------------------------------------------------ Verse
write('Verse-1B-Base', head('Epode Verse 1B (Verse-1B-Base)', 'Verse-1B-Base',
      'A 1.12B-parameter sparse mixture-of-experts language model with 0.31B parameters active per token, pretrained from '
      'scratch on about 50B tokens and mid-trained on 4.2B more. It is a **base model**.')
      + quick('Verse-1B-Base', '\n\nThe end of pretraining (before mid-training) is the revision `pretrain-24000`:\n'
              '`AutoModelForCausalLM.from_pretrained(repo, revision="pretrain-24000", trust_remote_code=True, dtype=torch.bfloat16)`.')
      + '''
## Architecture

''' + arch([('Total / active parameters', '1.12B / 0.31B per token'),
            ('Layers, width', '16 layers, d_model 1280; 10 query heads, 2 key-value heads (GQA), head dim 128'),
            ('MoE', 'first layer dense (SwiGLU FFN 3072); then 48 routed experts (FFN 320), top-4, sigmoid router, dropless, plus one shared expert (FFN 1280)'),
            ('Attention', 'sliding window 1024; a global layer every 4th layer and the last; RoPE base 1e5; per-head q/k RMSNorm; sigmoid output gate; value residual from layer 0'),
            ('Output', 'final RMSNorm, logit soft-cap 30, head tied to the embedding (input scaled by sqrt(d_model))'),
            ('Context', '4,096 tokens'), ('Tokenizer', '49,152-token byte-level BPE (same as Note); end-of-text id 0'),
            ('Weights', 'safetensors: 2-D weights bf16; norms, router, value-residual weights and balancing biases fp32')]) + f'''

## Evaluation

![Epode Verse against public base models of the same size tier](assets/bars_verse.png)

Every bar comes from the same harness; the models compared have the same total size and are listed with their active parameters per token.

{HARNESS}

{evaltab(VERSE)}

{bosnote('verse')}

<details><summary>Training-time quick checks (earlier internal harness, not comparable)</summary>

Internal harness on samples (MMLU zero-shot letter format on 2,000 questions, GSM8K 400, MBPP 200, HumanEval raw
prompts): final model avg8 63.18, MMLU 43.05, GSM8K 34.5, MBPP 20.5, HumanEval 16.46; end of pretraining avg8 61.62, MMLU
41.10, GSM8K 18.25, MBPP 15.0, HumanEval 15.85. Kept for the training record only.
</details>

## Training

- **Pretraining:** 24,000 steps, about 2.1M tokens per step, about 50B tokens, on two NVIDIA B300 GPUs trained as two
  DiLoCo workers (outer synchronisation every 250 steps). Warmup-stable-decay schedule, peak LR 1.5e-3, decay over the last
  20%. Stable mix: knowledge-dense text 58% (FineWeb-Edu, DCLM, scholarly PDFs, Wikipedia, Cosmopedia), code 13.5%, maths
  13.5%, Chinese 6%, question-format data 6%. The decay mix raised question-format and instruction data to about 30%.
- **Mid-training:** 2,000 steps (4.2B tokens) from the end of pretraining, LR 3e-4 decayed to 0. Mix: 17% general web
  (DCLM-baseline, top half by its quality score); commonsense text and items (WikiHow, SWAG, ROCStories, GenericsKB,
  ConceptNet, ATOMIC, QASC); knowledge text replay; question-format knowledge; answer-checked maths solutions; test-passing
  code.

## Decontamination

Every training document or item was checked against a 13-gram index of all evaluation sets and dropped on any match.
Benchmark *train* splits (ARC, SciQ, HellaSwag, PIQA, WinoGrande, QASC) were used; their test and validation splits used
for scoring were not. OpenBookQA train was left out because 2.2% of its items nearly duplicate test items.

## Files

- `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`,
  `configuration_epode.py`, `modeling_epode.py`: the released model (mid-training step 2,000).
- Revision [`pretrain-24000`]({URL}Verse-1B-Base/tree/pretrain-24000): the end of pretraining, same format.
- Branch [`archive-original`]({URL}Verse-1B-Base/tree/archive-original): the previous contents of this repository
  (the internal training, data and evaluation scripts in `code/`).

''' + LIMITS + '\n' + cite())

# ------------------------------------------------------------------ Canto
rc, re6 = rot['canto'], rot['canto_e06']
write('Canto-3.3B-Base', head('Epode Canto 3.3B (Canto-3.3B-Base)', 'Canto-3.3B-Base',
      'A 3.30B-parameter sparse mixture-of-experts language model with 0.87B parameters active per token: pretrained from '
      'scratch on 107.8B tokens, then a long-context anneal, two short targeted training stages (0.17B tokens) and a '
      '4.2B-token mid-training stage. It is a **base model** (see [Training](#training) for exactly what each stage used).')
      + quick('Canto-3.3B-Base', '\n\nThe checkpoint mid-training started from (E06) is the revision `e06-start`, in the same format.')
      + '''
## Architecture

''' + arch([('Total / active parameters', '3.30B / 0.87B per token'),
            ('Layers, width', '24 layers, d_model 1536; 12 query heads, 4 key-value heads (GQA), head dim 128'),
            ('MoE', 'first layer dense (SwiGLU FFN 4096); then 64 routed experts (FFN 384), top-8, sigmoid router, plus one shared expert (FFN 1536)'),
            ('Attention', 'sliding window 1024 with RoPE base 1e5; a global layer every 4th layer and the last, RoPE base 1e6; per-head q/k RMSNorm; sigmoid output gate; value residual from layer 0'),
            ('Output', 'final RMSNorm, logit soft-cap 30, separate (untied) output head, unscaled input embedding'),
            ('Context', '4,096 tokens'),
            ('Tokenizer', 'OpenAI `cl100k_base` as `tokenizer.json` (100,277 tokens; embedding rows padded to 100,352); end-of-text id 100257'),
            ('Weights', 'safetensors (2 shards): 2-D weights bf16; norms, router, value-residual weights and balancing biases fp32')]) + f'''

## Evaluation

![Epode Canto against public base models of the same size tier](assets/bars_canto.png)

Every bar comes from the same harness; the models compared have the same total size and are listed with their active parameters per token.

{HARNESS}

{evaltab(CANTO, [('C-Eval (valid, 5-shot)', SUITE['canto']['ceval']), ('CMMLU (5-shot)', SUITE['canto']['cmmlu']),
                 ('BBH (3-shot CoT)', SUITE['canto']['bbh']), ('MATH (minerva, 4-shot)', SUITE['canto']['math'])])}

{bosnote('canto')}

**Option-letter bias (C-Eval rotation test).** Each of the {rc["questions"]:,} C-Eval validation questions is asked four
times with the options rotated (the correct answer moves with its option), 5-shot, lm-eval's C-Eval prompt:

| | `e06-start` (E06, before mid-training) | **this model** |
|---|---:|---:|
| accuracy, original option order | {re6["acc_rot0"]:.2f} | **{rc["acc_rot0"]:.2f}** |
| accuracy, mean of the four orders | {re6["acc_mean"]:.2f} | **{rc["acc_mean"]:.2f}** |
| correct in all four orders | {re6["all4"]:.2f} | **{rc["all4"]:.2f}** |
| answers that are A / B / C / D (25 each if unbiased) | {" / ".join(f'{re6["pick"][x]:.1f}' for x in "ABCD")} | {" / ".join(f'{rc["pick"][x]:.1f}' for x in "ABCD")} |

The rotation scorer reads lm-eval's C-Eval prompts and few-shot examples and scores the answer letter directly; on the
original option order it gives {rc["acc_rot0"]:.2f} for this model, against {SUITE["canto"]["ceval"]:.2f} from lm-eval's own `ceval-valid` task
(most likely because the letter is tokenized after the prompt here rather than jointly with it).

<details><summary>Training-time quick checks (earlier internal harness, not comparable)</summary>

Internal harness on samples (MMLU zero-shot letter format on 2,000 questions, GSM8K 400, MBPP 200): this model avg8 67.89,
MMLU 49.35, GSM8K 48.5, MBPP 28.0, HumanEval 31.10 with the original prompts (23.78 with trailing whitespace stripped);
E06 avg8 65.29, MMLU 45.45, GSM8K 43.0, MBPP 15.0, HumanEval 34.76 (7.32). On that harness an earlier C-Eval check
of E06 (different prompt) found the answer stable under all four option orders on only 1.9% of questions; the
rotation test above replaces it. Kept for the training record only.
</details>

## Training

The stages, in order. Token counts are training tokens of each stage.

1. **Pretraining, 107.8B tokens** (the `global_tokens` count of the final pretraining checkpoint), warmup-stable-decay.
2. **Long-context anneal** and a 50/50 weight average of two long-context checkpoints, which carries the global layers'
   RoPE base of 1e6. Its token count is small and not included in the totals.
3. **Two targeted training stages, 0.17B tokens in total** (174.0M tokens: 125.9M, then 48.1M). Continued training at
   about 1% of the pretraining peak LR (1.3e-5, then 8e-6; warmup 16 / 12 steps, linear decay over the last 30%), two
   passes over each data pack, with 45% / 42% of every batch replaying pretraining-style text, and the loss on answer
   tokens only. The data were question-answer and code items in plain text: execution-tested Python functions (56,863), synthetic
   knowledge multiple-choice questions (half with letter answers, half with the answer text), the official *train* splits
   of GSM8K, MATH, PIQA, WinoGrande and science QA sets, 6,522 short worked maths solutions, 2,922 human-verified Chinese
   QA items, 1,516 human-written code solutions (including MBPP train), and 344 maths solutions from an earlier
   checkpoint of this model that reached the reference answer (final answer checked, steps not verified). There was no
   chat template, no preference tuning and no RL. Decontamination: an exact benchmark-question guard on every item, a
   13-gram check against the evaluation index for the knowledge and code items (second stage: 767 and 1,202 items dropped), and the
   validation goals of PIQA and WinoGrande excluded. Because these stages used benchmark train splits, scores on GSM8K,
   PIQA and WinoGrande partly measure format familiarity; the old internal check found GSM8K *train* problems scoring
   about 9 points above the test set.
4. **Mid-training, 4.2B tokens:** 2,000 steps on two GPUs trained as two DiLoCo workers (outer synchronisation every 250
   steps), LR 3e-4 with 100 warmup steps and linear decay; general web text (DCLM), commonsense text and items, knowledge
   text, answer-checked maths solutions and test-passing code. The released weights are the uniform average of
   mid-training steps 1,000 and 2,000.

Total: about 112B training tokens. Every mid-training document was checked against a 13-gram index of the evaluation
sets and dropped on any match; test and validation splits used for scoring were not trained on.

## Files

- `model-0000{{1,2}}-of-00002.safetensors` + index, `config.json`, `generation_config.json`, `tokenizer.json`,
  `tokenizer_config.json`, `configuration_epode.py`, `modeling_epode.py`: the released model.
- Branch [`archive-original`]({URL}Canto-3.3B-Base/tree/archive-original): the previous contents, kept for reference:
  `final_mid16.pt` (the same weights as the safetensors here) and `final.pt` (E06, the same weights as `e06-start`) as
  PyTorch pickles, and internal scripts.
- Revision [`e06-start`]({URL}Canto-3.3B-Base/tree/e06-start): E06, the checkpoint mid-training started from (after
  stage 3), in the release format.

''' + LIMITS + '\n' + cite())


# ------------------------------------------------------------------ revision pointers
def rev_card(repo, name, what):
    text = (yaml() + f'\n# {repo} — revision `{name}`\n\n{what}\n\nSame format and loading code as the main branch; pass '
            f'`revision="{name}"` to `from_pretrained`. The released model, its scores and the full description are on '
            f'[main]({URL}{repo}).\n\n' + LIMITS)
    open(os.path.join(H, 'cards', repo, f'README_{name}.md'), 'w').write(text); print('CARD', repo, name, len(text))


rev_card('Verse-1B-Base', 'pretrain-24000', 'Epode Verse 1B at the end of pretraining (step 24,000, about 50B tokens), '
         'before mid-training.')
rev_card('Canto-3.3B-Base', 'e06-start', 'Epode Canto 3.3B before mid-training (internal name E06): pretraining, the '
         'long-context anneal and the two targeted training stages (stages 1-3 of the main card). Mid-training started here.')
