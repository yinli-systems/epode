#!/usr/bin/env python3
"""On-policy preference pairs for instruction following + no looping (Canto chat v0.2, 2026-11-22; vLLM venv).
sample: N replies per prompt from an Epode chat export (vLLM + tools/vllm_epode plugin, chat template, T 0.8, top-p 0.95, up to
        1,536 tokens); a reply that hits the cap is 'truncated'.
pair:   a reply is GOOD if it passes every constraint (if_data.check), is not truncated and does not loop (fewer than 60% distinct
        8-word windows); otherwise BAD. Prompts with >= 1 good and >= 1 bad reply give one pair: chosen = the good reply with the
        highest reward (rm_server) minus 3 x rule penalty; rejected = a looping / truncated bad reply if any, else the bad reply with
        the highest reward (the most convincing failure). Prompts where all or none pass are skipped.
usage: if_pairs.py sample EXPORT_DIR ITEMS.jsonl OUT.jsonl [--n 4] ; if_pairs.py pair SAMPLES.jsonl PAIRS.jsonl [--rm URL]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def loops(t):
    w = t.split(); g = [' '.join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    return bool(g) and len(set(g)) < 0.6 * len(g)


def sample(a):
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(a.items)]
    items = [r for r in items if len(r['turns']) == 1]
    llm = LLM(model=a.export, dtype='bfloat16', gpu_memory_utilization=a.util, max_model_len=4096, seed=1234, attention_backend='TRITON_ATTN')
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{'role': 'user', 'content': r['turns'][0]['user']}], tokenize=False, add_generation_prompt=True) for r in items]
    sp = SamplingParams(n=a.n, temperature=0.8, top_p=0.95, max_tokens=1536, seed=1234)
    outs = llm.generate(prompts, sp)
    with open(a.out, 'w') as f:
        for r, o in zip(items, outs):
            r['samples'] = [{'text': c.text, 'truncated': c.finish_reason == 'length'} for c in o.outputs]
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('IFPAIRS_SAMPLED', len(items), 'x', a.n)


def pair(a):
    import urllib.request
    import if_data
    from style_rules import penalty
    rows = [json.loads(l) for l in open(a.samples)]
    n_pairs = n_all = n_none = 0; nloop = 0; out = open(a.out, 'w')
    for r in rows:
        t = r['turns'][0]; zh = r.get('lang') == 'zh'; cons = [tuple(x) for x in t['cons']]
        good, bad = [], []
        for s in r['samples']:
            ok = all(if_data.check(s['text'], cons, zh).values()) and not s['truncated'] and not loops(s['text'])
            (good if ok else bad).append(s)
        if not good: n_none += 1; continue
        if not bad: n_all += 1; continue
        cands = good + bad
        convs = [[{'role': 'user', 'content': t['user']}, {'role': 'assistant', 'content': s['text']}] for s in cands]
        req = urllib.request.Request(a.rm + '/score', data=json.dumps({'convs': convs}).encode(), headers={'Content-Type': 'application/json'})
        sc = json.loads(urllib.request.urlopen(req, timeout=600).read())['scores']
        for s, v in zip(cands, sc):
            s['score'] = v - 3.0 * penalty(t['user'], s['text'], r.get('lang', 'en'), True)[0]
        ch = max(good, key=lambda s: s['score'])
        lp = [s for s in bad if s['truncated'] or loops(s['text'])]
        rj = lp[0] if lp else max(bad, key=lambda s: s['score']); nloop += bool(lp)
        out.write(json.dumps({'id': r['id'], 'src': r['src'], 'messages': [{'role': 'user', 'content': t['user']}],
                              'chosen': ch['text'], 'rejected': rj['text']}, ensure_ascii=False) + '\n'); n_pairs += 1
    print(f'IFPAIRS {len(rows)} prompts -> {n_pairs} pairs ({nloop} with a looping / truncated rejected); skipped: all pass {n_all}, none pass {n_none}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['sample', 'pair'])
    ap.add_argument('a1'); ap.add_argument('a2'); ap.add_argument('a3', nargs='?')
    ap.add_argument('--n', type=int, default=4); ap.add_argument('--util', type=float, default=0.45); ap.add_argument('--rm', default='http://127.0.0.1:8300')
    a = ap.parse_args()
    if a.mode == 'sample':
        a.export, a.items, a.out = a.a1, a.a2, a.a3; sample(a)
    else:
        a.samples, a.out = a.a1, a.a2; pair(a)
