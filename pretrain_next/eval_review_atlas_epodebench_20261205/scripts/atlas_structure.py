"""Structural review of Epic Capability Atlas 10K (read-only; data treated as untrusted text).
Usage: python3 -I atlas_structure.py FULL.jsonl PROMPTS.jsonl OUT.json
"""
import collections
import hashlib
import json
import re
import statistics as st
import sys

full_p, prom_p, out_p = sys.argv[1:4]
recs = [json.loads(l) for l in open(full_p, encoding='utf-8')]
prom = {json.loads(l)['id']: json.loads(l) for l in open(prom_p, encoding='utf-8')}
R = {}
R['n'] = len(recs)
R['ids_unique'] = len({r['id'] for r in recs})
R['prompt_ids_match'] = sorted(prom) == sorted(r['id'] for r in recs)

C = collections.Counter
R['by_cat'] = dict(C(r['category_id'] for r in recs))
R['by_lang'] = dict(C(r['language'] for r in recs))
R['by_diff'] = dict(C(r['difficulty'] for r in recs))
R['by_split'] = dict(C(r['split'] for r in recs))
R['by_mode'] = dict(C(r['task_mode'] for r in recs))
R['answerability'] = dict(C(r.get('answerability') for r in recs))
R['answerability_by_cat'] = {c: dict(C(r.get('answerability') for r in recs if r['category_id'] == c)) for c in sorted(R['by_cat'])}


def text_of(r):
    parts = []
    for m in r.get('messages') or []:
        parts.append(f"[{m.get('role')}] {m.get('content')}")
    if r.get('raw_prefix'):
        parts.append('[raw_prefix] ' + str(r['raw_prefix']))
    return '\n'.join(parts)


def last_user(r):
    ms = [m for m in (r.get('messages') or []) if m.get('role') == 'user']
    return ms[-1]['content'] if ms else (r.get('raw_prefix') or '')


# prompt file must equal model-visible part of full
mism = 0
extra_keys = C()
for r in recs:
    p = prom[r['id']]
    for k in p:
        extra_keys[k] += 1
    if p.get('messages') != r.get('messages'):
        mism += 1
R['prompt_messages_mismatch'] = mism
R['prompt_keys'] = dict(extra_keys)
R['full_top_keys'] = dict(C(k for r in recs for k in r))

# lengths
lens = collections.defaultdict(list)
turns = collections.defaultdict(list)
for r in recs:
    t = text_of(r)
    lens[(r['language'], r['difficulty'])].append(len(t))
    turns[r['category_id']].append(len(r.get('messages') or []))
R['len_chars'] = {f'{a}/{b}': dict(min=min(v), med=int(st.median(v)), p95=sorted(v)[int(.95 * len(v))], max=max(v)) for (a, b), v in sorted(lens.items())}
R['turns_by_cat'] = {c: dict(C(v)) for c, v in sorted(turns.items())}

# template reuse: replace digits/names crude -> skeleton of last user message
def skel(s):
    s = re.sub(r'[0-9]+', '#', s)
    s = re.sub(r'\s+', ' ', s)
    return s

# question-stem (last line of last user turn) reuse
stem = C()
stem_by_cat = collections.defaultdict(C)
for r in recs:
    lu = last_user(r).strip().split('\n')[-1]
    k = (r['language'], skel(lu))
    stem[k] += 1
    stem_by_cat[r['category_id']][k] += 1
R['distinct_final_lines'] = len(stem)
R['final_line_top'] = [(k[0], k[1][:160], v) for k, v in stem.most_common(25)]
R['distinct_final_lines_by_cat'] = {c: len(v) for c, v in sorted(stem_by_cat.items())}

# exact dup of full visible text
h = C(hashlib.sha1(text_of(r).encode()).hexdigest() for r in recs)
R['exact_dup_visible'] = sum(v - 1 for v in h.values() if v > 1)

# char 8-gram shingle similarity across families within cat/lang (MinHash-lite via sampled shingles)
def shingles(s, n=8):
    s = re.sub(r'\s+', ' ', s)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}

by_cl = collections.defaultdict(list)
for r in recs:
    by_cl[(r['category_id'], r['language'])].append(r)
hi_pairs = 0
hi_examples = []
cross_split = 0
for key, rs in by_cl.items():
    sh = [(r, shingles(text_of(r))) for r in rs]
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            a, sa = sh[i]
            b, sb = sh[j]
            if a['scenario_family_id'] == b['scenario_family_id']:
                continue
            inter = len(sa & sb)
            if not inter:
                continue
            jac = inter / len(sa | sb)
            if jac >= 0.6:
                hi_pairs += 1
                if a['split'] != b['split']:
                    cross_split += 1
                if len(hi_examples) < 12:
                    hi_examples.append((a['id'], b['id'], round(jac, 3)))
R['near_dup_jaccard_ge_0.6_cross_family'] = hi_pairs
R['near_dup_cross_split'] = cross_split
R['near_dup_examples'] = hi_examples

# answer leakage heuristics: reference_guidance substring present in prompt
leak = []
for r in recs:
    ev = r.get('evaluation') or {}
    ref = (ev.get('reference_guidance') or '').strip()
    vis = text_of(r)
    pw = r.get('private_world_state') or {}
    for k in ('intended_reading', 'answer', 'gold', 'correct_option', 'final_state'):
        v = pw.get(k)
        if isinstance(v, str) and len(v) >= 12 and v in vis:
            leak.append((r['id'], k, v[:80]))
R['private_value_in_prompt'] = len(leak)
R['private_value_in_prompt_examples'] = leak[:15]

# rubric stats
ncrit = C(len((r.get('evaluation') or {}).get('semantic_criteria') or []) for r in recs)
nq = C(len((r.get('evaluation') or {}).get('quality_criteria') or []) for r in recs)
R['n_semantic_criteria'] = dict(ncrit)
R['n_quality_criteria'] = dict(nq)
crit_text = C()
for r in recs:
    for c in (r.get('evaluation') or {}).get('semantic_criteria') or []:
        crit_text[skel(c.get('description', ''))] += 1
R['distinct_criterion_texts'] = len(crit_text)
R['criterion_top'] = [(k[:140], v) for k, v in crit_text.most_common(15)]
R['pws_keys_by_cat'] = {c: dict(C(k for r in recs if r['category_id'] == c for k in (r.get('private_world_state') or {}))) for c in sorted(R['by_cat'])}
json.dump(R, open(out_p, 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ('n', 'ids_unique', 'prompt_ids_match', 'by_lang', 'by_diff', 'by_split', 'by_mode', 'answerability', 'prompt_messages_mismatch', 'prompt_keys', 'exact_dup_visible', 'distinct_final_lines', 'near_dup_jaccard_ge_0.6_cross_family', 'near_dup_cross_split', 'private_value_in_prompt', 'n_semantic_criteria', 'n_quality_criteria', 'distinct_criterion_texts')}, ensure_ascii=False, indent=0))
