"""On-policy preference pairs for DPO (vLLM venv).
sample: N replies per prompt from an Epode chat checkpoint (HF export dir + tools/vllm_epode plugin), chat_format template,
        T 0.9, top-p 0.95, up to 1,024 tokens; replies that hit the cap are marked truncated.
score:  Skywork-Reward-V2-Llama-3.1-8B scores every (conversation, reply); maths / code rows are also checked with
        verify_gen (answer vs reference, tests run). Pair choice per prompt:
          verifiable rows: chosen = best-scored correct reply, rejected = an incorrect one (prefer the best-scored, i.e. the
                           most convincing wrong answer); skipped if all or none are correct
          other rows:      among non-truncated replies, chosen = max of (reward - 0.25 * max(0, len/median_len - 1.5)),
                           rejected = min reward; skipped unless reward(chosen) - reward(rejected) >= 1.0
        Truncated or empty replies are always rejected-only.
usage: onpolicy_pairs.py sample KIND EXPORT_DIR PROMPTS.jsonl OUT.jsonl [--n 4] ; onpolicy_pairs.py score SAMPLES.jsonl PAIRS.jsonl"""
import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RM = '/opt/chat17/models/Skywork-Reward-V2-Llama-3.1-8B'


def sample(a):
    from vllm import LLM, SamplingParams
    import chat_format as CF
    rows = [json.loads(l) for l in open(a.prompts)]
    enc = CF.encoder(a.kind)
    llm = LLM(a.model, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=a.n, temperature=0.9, top_p=0.95, max_tokens=1024, seed=1234, stop_token_ids=[CF.END_ID[a.kind], CF.EOT_ID[a.kind]])
    keep, prompts = [], []
    for r in rows:
        msgs = [m for m in r['messages'] if m['role'] != 'system']
        while msgs and msgs[-1]['role'] == 'assistant': msgs.pop()
        if not msgs: continue
        ids = CF.prompt_ids(a.kind, msgs, enc)
        if len(ids) > 2800: continue
        keep.append(dict(r, messages=msgs)); prompts.append({'prompt_token_ids': ids})
    outs = llm.generate(prompts, sp, use_tqdm=False)
    with open(a.out, 'w') as f:
        for r, o in zip(keep, outs):
            r['samples'] = [dict(text=tok.decode(list(c.token_ids), skip_special_tokens=True).strip(), truncated=c.finish_reason != 'stop',
                                 n_tok=len(c.token_ids)) for c in o.outputs]
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('ONPOLICY_SAMPLED', len(keep), flush=True)


def score(a):
    from vllm import LLM
    import verify_gen as V
    rows = [json.loads(l) for l in open(a.samples)]
    llm = LLM(RM, runner='pooling', gpu_memory_utilization=a.util, max_model_len=8192, attention_backend='TRITON_ATTN', seed=1234)
    tok = llm.get_tokenizer()
    texts, where = [], []
    for i, r in enumerate(rows):
        for j, s in enumerate(r['samples']):
            conv = r['messages'] + [{'role': 'assistant', 'content': s['text']}]
            texts.append(tok.apply_chat_template(conv, tokenize=False)); where.append((i, j))
    outs = llm.reward(texts, use_tqdm=False)
    for (i, j), o in zip(where, outs):
        d = o.outputs.data; rows[i]['samples'][j]['rm'] = float(d.flatten()[-1]) if hasattr(d, 'flatten') else float(d[-1])
    n_pair = 0; why = {}
    with open(a.pairs, 'w') as f:
        for r in rows:
            S = [s for s in r['samples'] if s['text']]
            if r.get('task') in ('gsm', 'math', 'code'):
                for s in S:
                    rr = dict(r, messages=r['messages'] + [{'role': 'assistant', 'content': s['text']}]); rr.pop('drop', None)
                    s['ok'] = not s['truncated'] and not V.check(json.dumps(rr, ensure_ascii=False)).get('drop')
                good = sorted([s for s in S if s['ok']], key=lambda s: -s['rm']); bad = sorted([s for s in S if not s['ok']], key=lambda s: -s['rm'])
                if not good or not bad: why['verif_skip'] = why.get('verif_skip', 0) + 1; continue
                c, rj = good[0], bad[0]
            else:
                ok = [s for s in S if not s['truncated']]
                if len(ok) < 1 or len(S) < 2: why['few'] = why.get('few', 0) + 1; continue
                med = statistics.median(s['n_tok'] for s in ok)
                c = max(ok, key=lambda s: s['rm'] - 0.25 * max(0.0, s['n_tok'] / max(1, med) - 1.5))
                rj = min(S, key=lambda s: s['rm'] if not s['truncated'] else -1e9)
                if c is rj or c['rm'] - rj['rm'] < 1.0: why['margin'] = why.get('margin', 0) + 1; continue
            f.write(json.dumps(dict(id=r.get('id'), src=r.get('src'), lang=r.get('lang'), task=r.get('task'), messages=r['messages'],
                                    chosen=c['text'], rejected=rj['text'], rm_chosen=c['rm'], rm_rejected=rj['rm']), ensure_ascii=False) + '\n')
            n_pair += 1
    print('ONPOLICY_PAIRS', n_pair, 'of', len(rows), json.dumps(why), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='+')
    ap.add_argument('--n', type=int, default=4); ap.add_argument('--util', type=float, default=0.4)
    a = ap.parse_args()
    if a.cmd == 'sample':
        a.kind, a.model, a.prompts, a.out = a.args; sample(a)
    else:
        a.samples, a.pairs = a.args; score(a)
