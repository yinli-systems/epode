"""Chat-quality evaluation (vLLM venv).
gen:   multi-turn replies to the fixed user turns of the chat suites (/opt/chat17/evalsets/*.jsonl: MT-Bench 80, empathy
       en / zh 30 + 30 (three user turns each), Chinese chat 30, video-prompt rewrite / script editing 16). Each model
       replies to its own earlier replies. Epode models use chat_format's token-level template (exactly as trained) and
       stop at the end-of-turn id; public models use their own chat template. Sampling T 0.7, top-p 0.9, seed 1234,
       up to 1,024 new tokens per turn.
judge: pairwise comparison of two transcripts by an LLM judge, in both orders (position bias cancels); per conversation:
       win (both orders), loss, or tie (anything else). Plus a 1-10 absolute score of each transcript. Criteria: helpful
       and correct, warm and emotionally attuned where it matters, natural and not robotic, answers in the user's language,
       appropriate length. Ties and parse failures are reported.
usage: chat_eval.py gen NAME MODEL [--epode verse1b|canto3b] ;  chat_eval.py judge NAME_A NAME_B [--judge DIR] ;
       chat_eval.py score NAME [--judge DIR]"""
import argparse, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
O = '/opt/chat17/chat_eval'; SUITES = ['mt_bench', 'empathy_en', 'empathy_zh', 'zh_chat', 'rewrite']
JUDGE = '/opt/chat17/models/Qwen3-Next-80B-A3B-Instruct-FP8'   # judge differs from the teacher (Qwen3-30B-A3B-2507)
PAIR = """You are an expert evaluator of AI assistants. Compare two assistants' replies to the same user over one conversation.
Judge the WHOLE conversation of each assistant on: (1) helpfulness and factual / logical correctness; (2) emotional
attunement: when the user shares feelings, does the reply acknowledge them sincerely and specifically, without being
syrupy, preachy or formulaic; (3) naturalness: does it sound like a thoughtful human, not robotic boilerplate, needless
lists or disclaimers; (4) replying in the user's language; (5) appropriate length. Mistakes, repetition, incoherence,
or wrong language are serious faults. Do not prefer a reply just because it is longer.

{conv}

First write a short comparison (at most 5 sentences), then the verdict on its own line: [[A]] if Assistant A is better,
[[B]] if Assistant B is better, [[C]] for a tie."""
SINGLE = """You are an expert evaluator of AI assistants. Rate the assistant over this whole conversation from 1 to 10 for
helpfulness and correctness, emotional attunement where the user shares feelings, naturalness (human, not robotic),
using the user's language, and appropriate length. Mistakes, repetition, incoherence or wrong language are serious faults.

{conv}

Write one or two sentences of justification, then "Rating: [[X]]" with X from 1 to 10."""


def suites():
    rows = []
    for s in SUITES:
        for l in open(f'/opt/chat17/evalsets/{s}.jsonl'):
            r = json.loads(l); r['suite'] = s; rows.append(r)
    return rows


def gen(a):
    from vllm import LLM, SamplingParams
    rows = suites()
    if a.epode:
        import chat_format as CF
        enc = CF.encoder(a.epode); stop = [CF.END_ID[a.epode], CF.EOT_ID[a.epode]]
        llm = LLM(a.model, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=int(os.environ.get('CSEED', '1234')))
        tok = llm.get_tokenizer()
        render = lambda msgs: {'prompt_token_ids': CF.prompt_ids(a.epode, msgs, enc)[-3000:]}
        sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1024, seed=int(os.environ.get('CSEED', '1234')), stop_token_ids=stop)
        dec = lambda o: tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True)
    else:
        llm = LLM(a.model, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=a.util, attention_backend='TRITON_ATTN', seed=1234,
                  trust_remote_code=True)
        tok = llm.get_tokenizer()
        kw = {'enable_thinking': False} if 'qwen3' in a.model.lower() else {}
        render = lambda msgs: {'prompt_token_ids': tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)}
        sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1024, seed=1234)
        dec = lambda o: o.outputs[0].text
    convs = [[] for _ in rows]
    for t in range(max(len(r['users']) for r in rows)):
        live = [i for i, r in enumerate(rows) if t < len(r['users'])]
        for i in live: convs[i].append({'role': 'user', 'content': rows[i]['users'][t]})
        outs = llm.generate([render(convs[i]) for i in live], sp, use_tqdm=False)
        for i, o in zip(live, outs):
            convs[i].append({'role': 'assistant', 'content': dec(o).strip(), 'finish': o.outputs[0].finish_reason})
    os.makedirs(O, exist_ok=True)
    with open(f'{O}/{a.name}.jsonl', 'w') as f:
        for r, c in zip(rows, convs):
            f.write(json.dumps(dict(id=r['id'], suite=r['suite'], lang=r.get('lang'), conv=c), ensure_ascii=False) + '\n')
    print('CHAT_GEN_DONE', a.name, len(rows), 'truncated', sum(m.get('finish') == 'length' for c in convs for m in c if m['role'] == 'assistant'), flush=True)


def show(conv, tag=None):
    out = []
    for m in conv:
        who = 'USER' if m['role'] == 'user' else (f'ASSISTANT {tag}' if tag else 'ASSISTANT')
        out.append(f'{who}: {m["content"]}')
    return '\n\n'.join(out)


def judge_llm(a):
    from vllm import LLM, SamplingParams
    llm = LLM(a.judge, gpu_memory_utilization=a.util, max_model_len=16384, attention_backend='TRITON_ATTN', seed=1234)
    return llm, SamplingParams(temperature=0.0, max_tokens=600)


def judge(a):
    A = {json.loads(l)['id']: json.loads(l) for l in open(f'{O}/{a.name}.jsonl')}
    B = {json.loads(l)['id']: json.loads(l) for l in open(f'{O}/{a.other}.jsonl')}
    ids = [i for i in A if i in B]
    llm, sp = judge_llm(a)
    def prompt(x, y):
        return [{'role': 'user', 'content': PAIR.format(conv=f'=== Assistant A ===\n{show(x["conv"], "A")}\n\n=== Assistant B ===\n{show(y["conv"], "B")}')}]
    outs = llm.chat([prompt(A[i], B[i]) for i in ids] + [prompt(B[i], A[i]) for i in ids], sp, use_tqdm=False)
    v = lambda o: (re.findall(r'\[\[([ABC])\]\]', o.outputs[0].text) or ['?'])[-1]
    res, per = {}, []
    for k, i in enumerate(ids):
        v1, v2 = v(outs[k]), v(outs[k + len(ids)])          # order 1: A=name; order 2: A=other
        r = 'win' if (v1, v2) == ('A', 'B') else 'loss' if (v1, v2) == ('B', 'A') else 'tie'
        s = res.setdefault(A[i]['suite'], dict(win=0, tie=0, loss=0, unparsed=0)); s[r] += 1; s['unparsed'] += (v1 == '?') + (v2 == '?')
        per.append(dict(id=i, result=r, v1=v1, v2=v2, why1=outs[k].outputs[0].text[-600:]))
    tot = {k: sum(s[k] for s in res.values()) for k in ('win', 'tie', 'loss', 'unparsed')}
    n = len(ids); tot['win_rate'] = round((tot['win'] + 0.5 * tot['tie']) / max(1, n), 4)
    out = dict(a=a.name, b=a.other, judge=os.path.basename(a.judge), n=n, total=tot, by_suite=res)
    json.dump(dict(out, per=per), open(f'{O}/pair_{a.name}__vs__{a.other}.json', 'w'), indent=1, ensure_ascii=False)
    print('CHAT_PAIR', json.dumps(out, ensure_ascii=False), flush=True)


def score(a):
    rows = [json.loads(l) for l in open(f'{O}/{a.name}.jsonl')]
    llm, sp = judge_llm(a)
    outs = llm.chat([[{'role': 'user', 'content': SINGLE.format(conv=show(r['conv']))}] for r in rows], sp, use_tqdm=False)
    by = {}
    for r, o in zip(rows, outs):
        m = re.findall(r'Rating:\s*\[\[(\d+(?:\.\d+)?)\]\]', o.outputs[0].text)
        if m: by.setdefault(r['suite'], []).append(float(m[-1]))
    res = {s: round(sum(v) / len(v), 3) for s, v in by.items()}
    allv = [x for v in by.values() for x in v]; res['all'] = round(sum(allv) / max(1, len(allv)), 3)
    json.dump(dict(name=a.name, judge=os.path.basename(a.judge), scores=res), open(f'{O}/score_{a.name}.json', 'w'), indent=1)
    print('CHAT_SCORE', a.name, json.dumps(res), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('name'); ap.add_argument('other', nargs='?')
    ap.add_argument('--epode', default=''); ap.add_argument('--judge', default=JUDGE); ap.add_argument('--util', type=float, default=0.3)
    a = ap.parse_args()
    if a.cmd == 'gen': a.model = a.other; gen(a)
    elif a.cmd == 'judge': judge(a)
    else: score(a)
