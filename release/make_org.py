"""Landing page of huggingface.co/Epode (the README Space; Epode is a personal account, so it shows as a Space, not an org card) and the one-line family notes for the two public repos
that are not part of the MoE family, from the same measured rows as the model cards (make_cards.py).
usage: python release/make_org.py   -> release/cards/_org/README.md, release/cards/_org/index.html, release/cards/_org/notes.json"""
import json, os, sys
sys.argv = sys.argv[:1]
H = os.path.dirname(os.path.abspath(__file__))
import importlib.util
spec = importlib.util.spec_from_file_location('mc', os.path.join(H, 'make_cards.py')); mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)          # also (re)writes the model cards; reuses family(), FOOT, HARNESS

O = os.path.join(H, 'cards', '_org'); os.makedirs(O, exist_ok=True)
def compact():
    """Small family table for the landing page: size, tokens and six scores (the model cards keep the full table)."""
    rows = ['| Model | Total / active | Tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | MBPP |', '|---|---|---|--:|--:|--:|--:|--:|--:|']
    for name, repo, p, t, tk, r in mc.FAMILY:
        g = (lambda k: r.get(mc.SAGA_KEYS[k])) if repo is None else r.get
        label = f'[{name}]({mc.URL}{repo})' if repo else f'{name} (preview)'
        rows.append(f'| {label} | {p.replace(" / ", " / ")} | {t} | ' + ' | '.join(mc.f2(g(k)) for k in
                    ('avg8', 'mmlu_5shot', 'mmlu_pro_5shot', 'gsm8k_8shot_cot', 'humaneval', 'mbpp')) + ' |')
    return '\n'.join(rows)


table = compact()
readme = f'''---
title: Epode MoE base family
emoji: 🎼
short_description: Sparse MoE base models, 0.5B to 7B, from scratch
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
---

# Epode

**Epode** is a family of sparse mixture-of-experts language models trained from scratch on a small compute budget: four
base models from 0.5B to 7B parameters, each trained on 47B to 112B tokens, with a hand-written inference engine for
serving. It is a final-year project at the School of Computer Science, University of Birmingham.

## Epode MoE base models

{table}

Saga 7B is still training (its row is the newest scored weight average). Same harness for every number: lm-eval 0.4.13,
full test sets, greedy decoding; avg8 = mean of eight 0-shot commonsense and science tasks. The full tables (HumanEval+,
MBPP+, every avg8 task) are in each model card.

All four use the same architecture family (sigmoid-routed experts with a shared expert, sliding-window plus global
attention, logit soft-cap) and load with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` from one
shared `modeling_epode.py`. They are base models for research (weights CC BY-NC 4.0); the model repositories are
private until the project is submitted.

## Epode Saga 7B (preview)

![Epode Saga 7B against public base models of the same size tier](bars_saga.png)

Saga 7B is still training (the bars are its newest scored weight average, Saga v2-preview); its weights will be released
when the run ends. Every bar comes from the same harness; the models compared are 6.4B to 7.3B in total size.

## Other models on this account

[Prelude-1B-Base](https://huggingface.co/Epode/Prelude-1B-Base) and [Lyric-135M](https://huggingface.co/Epode/Lyric-135M)
are earlier, separate single-GPU experiments (dense Llama-style models trained on one NVIDIA L20). They are not part of
the MoE family above and use a different harness.
'''
open(os.path.join(O, 'README.md'), 'w').write(readme)
body = readme.split('---', 2)[2]          # the card without its YAML header, rendered in the page by marked
html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Epode MoE base family</title><style>'
        ':root{--bg:#fff;--ink:#1f2328;--muted:#57606a;--line:#d0d7de;--head:#f6f8fa}'
        '@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--ink:#e6edf3;--muted:#8b949e;--line:#30363d;--head:#161b22}}'
        'body{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;margin:0}'
        'main{max-width:1100px;margin:0 auto;padding:24px 16px}a{color:#2f81f7}'
        'table{border-collapse:collapse;display:block;overflow-x:auto;margin:10px 0;font-size:12px;width:max-content;max-width:100%}'
        'th,td{border:1px solid var(--line);padding:3px 8px;white-space:nowrap;line-height:1.35}th{background:var(--head);font-weight:600}'
        'td:nth-child(n+4),th:nth-child(n+4){text-align:right}img{max-width:100%;height:auto}code{background:var(--head);padding:1px 4px;border-radius:4px}'
        'p,li{color:var(--ink)}</style></head><body><main id="c"></main>'
        '<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>'
        '<script>const md=' + json.dumps(body) + ';document.getElementById("c").innerHTML=marked.parse(md);</script>'
        '</body></html>\n')
open(os.path.join(O, 'index.html'), 'w').write(html)
note = ('> **Not part of the Epode MoE base family.** This is an earlier, separate single-GPU experiment (a dense Llama-style '
        'model trained on one NVIDIA L20). The Epode mixture-of-experts base models (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B) '
        'are listed on the [Epode page](https://huggingface.co/spaces/Epode/README).\n')
json.dump({'Epode/Prelude-1B-Base': note, 'Epode/Lyric-135M': note}, open(os.path.join(O, 'notes.json'), 'w'), indent=1)
print('ORG', len(readme))
