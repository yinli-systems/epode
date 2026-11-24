"""Round-2 on-policy pair builder. stages: student | teacher | rm | pairs. usage: r2_gen.py STAGE WORKDIR [HFX]"""
import json, os, sys, re, random
W = sys.argv[2]; P = f'{W}/prompts.jsonl'
rows = [json.loads(l) for l in open(P)]
PERSONA = """You are Saga, a bright, warm and quick-witted assistant: think "brilliant friend who happens to be an expert".
How you write:
- Lead with the substance in the first sentence. Never open with filler ("Great question", "Certainly!", "Of course", "I understand", "当然可以", "好的，").
- Sound like a real person: natural rhythm, varied sentence length, concrete details and examples, light humor when it fits. Have a point of view and say it plainly, with reasons.
- When someone shares feelings, respond to their specific situation with sincere, grounded empathy - no clichés, no lecturing, no therapy-speak, no generic lists of tips unless they ask.
- Reply in the user's language; for Chinese write fluent, idiomatic, colloquial Chinese.
- Use formatting (lists, headers, tables, code blocks) only when it genuinely helps; conversation stays prose.
- Never repeat yourself: no restating the question, no recap of earlier turns, no reused phrases or structures from your previous replies. Every turn adds something new.
- For math, code and logic: be rigorous, show the key steps, and state the final answer clearly. Follow every explicit instruction and formatting constraint exactly.
- Length: as long as needed, no longer. No sign-off questions like "Let me know if you need anything else"."""
def stage_student(hfx):
    from vllm import LLM, SamplingParams
    import chat_format as CF
    enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
    llm = LLM(hfx, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=float(os.environ.get('UTIL','0.25')), attention_backend='TRITON_ATTN', seed=3)
    tok = llm.get_tokenizer()
    ins = [{'prompt_token_ids': CF.prompt_ids('saga7b', r['messages'], enc)[-6000:]} for r in rows]
    outs_s = llm.generate(ins, SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=1200, seed=3, stop_token_ids=stop))
    outs_g = llm.generate(ins, SamplingParams(temperature=0.0, max_tokens=1200, stop_token_ids=stop))
    with open(f'{W}/student.jsonl', 'w') as f:
        for r, o, g in zip(rows, outs_s, outs_g):
            c = [dict(text=tok.decode(list(x.token_ids), skip_special_tokens=True).strip(), finish=x.finish_reason, src='s') for x in o.outputs]
            c.append(dict(text=tok.decode(list(g.outputs[0].token_ids), skip_special_tokens=True).strip(), finish=g.outputs[0].finish_reason, src='g'))
            f.write(json.dumps(dict(id=r['id'], cands=c), ensure_ascii=False) + '\n')
def stage_teacher():
    from vllm import LLM, SamplingParams
    T = os.environ['TEACHER']
    llm = LLM(T, max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL','0.30')), seed=5, attention_backend='TRITON_ATTN')
    convs = [[{'role': 'system', 'content': PERSONA}] + r['messages'] for r in rows]
    outs = llm.chat(convs, SamplingParams(n=2, temperature=0.75, top_p=0.9, max_tokens=1800, seed=5), use_tqdm=True)
    with open(f'{W}/teacher.jsonl', 'w') as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps(dict(id=r['id'], cands=[dict(text=x.text.strip(), finish=x.finish_reason, src='t') for x in o.outputs]), ensure_ascii=False) + '\n')
def stage_rm():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    RM = os.environ['RM']
    tk = AutoTokenizer.from_pretrained(RM); m = AutoModelForSequenceClassification.from_pretrained(RM, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()
    S = {json.loads(l)['id']: json.loads(l)['cands'] for l in open(f'{W}/student.jsonl')}
    Tt = {json.loads(l)['id']: json.loads(l)['cands'] for l in open(f'{W}/teacher.jsonl')}
    jobs = []
    for r in rows:
        for j, c in enumerate(Tt.get(r['id'], []) + S.get(r['id'], [])):
            jobs.append((r['id'], j, tk.apply_chat_template(r['messages'] + [{'role': 'assistant', 'content': c['text']}], tokenize=True)[-4096:]))
    jobs.sort(key=lambda x: len(x[2])); sc = {}
    i = 0
    while i < len(jobs):
        L = len(jobs[i][2]); bs = max(1, min(64, 65536 // max(1, L))); b = jobs[i:i + bs]; i += bs
        ml = max(len(x[2]) for x in b)
        ids = torch.tensor([[tk.pad_token_id or 0] * (ml - len(x[2])) + x[2] for x in b], device='cuda')
        am = torch.tensor([[0] * (ml - len(x[2])) + [1] * len(x[2]) for x in b], device='cuda')
        with torch.no_grad(): s = m(input_ids=ids, attention_mask=am).logits[:, 0].float().tolist()
        for x, v in zip(b, s): sc.setdefault(x[0], {})[x[1]] = v
    json.dump(sc, open(f'{W}/rm.json', 'w'))
    print('RM_DONE', len(jobs))
def units(s): return re.findall(r'[一-鿿]|[A-Za-z0-9\']+', s)
def rep4(s):
    u = units(s); g = [tuple(u[i:i+4]) for i in range(len(u) - 3)]
    return 0 if not g else 1 - len(set(g)) / len(g)
def looped(s):  # linear-time: some 8-unit gram occurs >= 3 times, or one line repeated >= 3 times
    from collections import Counter
    u = units(s); g = Counter(tuple(u[i:i+8]) for i in range(len(u) - 7))
    if g and max(g.values()) >= 3: return True
    ln = [x.strip() for x in s.split('\n') if len(x.strip()) > 15]
    return bool(ln) and max(Counter(ln).values()) >= 3
FILLER = re.compile(r'^(great question|certainly|of course|sure[,!]|absolutely|i understand|当然|好的[，,]|没问题|这是一个很好的问题)', re.I)
def copy_prev(s, msgs):
    prev = ' '.join(m['content'] for m in msgs if m['role'] == 'assistant')
    if not prev: return 0
    a, b = units(s), set()
    pu = units(prev); b = {tuple(pu[i:i+8]) for i in range(len(pu) - 7)}
    g = [tuple(a[i:i+8]) for i in range(len(a) - 7)]
    return sum(x in b for x in g) / max(1, len(g))
def if_check(r, text):
    from lm_eval.tasks.ifeval import instructions_registry as IR
    ok = True
    for g in r['gt']:
        for iid, kw in zip(g['instruction_id'], g['kwargs']):
            inst = IR.INSTRUCTION_DICT[iid](iid); kw = {k: v for k, v in (kw or {}).items() if v is not None}
            inst.build_description(**kw)
            a = inst.get_instruction_args()
            if a and 'prompt' in a: inst.build_description(prompt=r['messages'][-1]['content'])
            ok &= bool(text.strip()) and inst.check_following(text)
    return ok
def _score_row(args):
    r, cs, s = args
    scored = []
    for j, c in enumerate(cs):
        t = c['text']; pen = 0.0
        if not t or len(units(t)) < 2: pen += 8
        lp = looped(t)
        if lp: pen += 6
        pen += 12 * max(0.0, rep4(t) - 0.08) + 6 * copy_prev(t, r['messages'])
        if c['finish'] == 'length': pen += 4
        if FILLER.search(t.strip()): pen += 1.0
        if r['lang'] == 'zh' and sum('\u4e00' <= ch <= '\u9fff' for ch in t) < 0.15 * max(1, len(t)): pen += 4
        ifok = None
        if r.get('gt'):
            try: ifok = if_check(r, t)
            except Exception: ifok = None
            if ifok is False: pen += 5
        v = s.get(str(j), s.get(j))
        scored.append((float(v) - pen, j, c, ifok, lp))
    return r, scored
def stage_pairs():
    from multiprocessing import Pool
    S = {json.loads(l)['id']: json.loads(l)['cands'] for l in open(f'{W}/student.jsonl')}
    Tt = {json.loads(l)['id']: json.loads(l)['cands'] for l in open(f'{W}/teacher.jsonl')}
    sc = json.load(open(f'{W}/rm.json'))
    jobs = []
    for r in rows:
        cs = Tt.get(r['id'], []) + S.get(r['id'], []); s = sc.get(r['id'], {})
        if cs and len(s) >= len(cs): jobs.append((r, cs, s))
    pairs, sft, st = [], [], dict(n=0, pairs=0, teacher_chosen=0, if_rows=0, loops=0)
    with Pool(96) as pool:
        for r, scored in pool.imap_unordered(_score_row, jobs, chunksize=8):
            st['n'] += 1; st['loops'] += sum(1 for x in scored if x[4] and x[2]['src'] != 't')
            scored.sort(key=lambda x: -x[0]); best = scored[0]
            studs = [x for x in scored if x[2]['src'] != 't']
            if not studs: continue
            rej = studs[-1]
            tb = max([x for x in scored if x[2]['src'] == 't'], key=lambda x: x[0], default=None)
            if tb and tb[3] is not False and not tb[4] and tb[2]['finish'] != 'length':
                sft.append(dict(id=r['id'], src='r2_persona', messages=r['messages'] + [{'role': 'assistant', 'content': tb[2]['text']}]))
            if r.get('gt') and best[3] is False: continue
            if best[0] - rej[0] < 1.0: continue
            if best[2]['src'] != 't' and best[0] - rej[0] < 1.5: continue
            kind = 'r2_loop' if rej[4] else ('r2_if' if r.get('gt') else f"r2_{r['kind']}_{r['lang']}")
            pairs.append(dict(id=r['id'], kind=kind, messages=r['messages'], chosen=best[2]['text'], rejected=rej[2]['text'],
                              margin=round(best[0] - rej[0], 2), chosen_src=best[2]['src']))
            st['pairs'] += 1; st['teacher_chosen'] += best[2]['src'] == 't'; st['if_rows'] += bool(r.get('gt'))
    with open(f'{W}/pairs.jsonl', 'w') as f:
        for p in pairs: f.write(json.dumps(p, ensure_ascii=False) + '\n')
    with open(f'{W}/persona_sft.jsonl', 'w') as f:
        for p in sft: f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print('PAIRS', json.dumps(st), 'sft', len(sft), flush=True)
if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'student': stage_student(sys.argv[3])
    elif st == 'teacher': stage_teacher()
    elif st == 'rm': stage_rm()
    else: stage_pairs()
