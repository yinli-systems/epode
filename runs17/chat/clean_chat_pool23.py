#!/usr/bin/env python3
"""Normalise + filter the public chat / preference / reasoning pool (dl_chat_pool23.py output), 2026-11-23.
Every source -> {"id", "src", "messages": [{"role", "content"}...]} (SFT, ends with an assistant turn) or
{"id", "src", "messages": prompt turns, "chosen", "rejected"} (preference). Filters, each counted per source:
  roles      only system / user / assistant, alternating, last turn = assistant (SFT) / user (preference prompt)
  language   English or Chinese only (share of Latin + CJK letters among all letters >= 0.9)
  length     assistant reply 2-12,000 characters; whole conversation <= 14,000 characters (~3.5K tokens, our 4K context)
  loops      reply drops if < 60% of its 8-word windows are distinct or > 30% of its lines repeat (the Saga failure mode:
             never teach repetition); for preference rows this applies to "chosen" only
  slop       replies opening with "As an AI language model" / "As a large language model"
  dedup      normalised first user message (per output file)
Decontamination runs afterwards (decon_chat.py check, 13-grams against every scored set incl. IFEval / chat evals).
usage: clean_chat_pool23.py RAW_DIR OUT_DIR"""
import collections, glob, gzip, hashlib, json, os, re, sys
import pyarrow.parquet as pq
RAW, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
LAT = re.compile(r'[A-Za-z]'); CJK = re.compile(r'[一-鿿㐀-䶿]'); LET = re.compile(r'[^\W\d_]', re.U)
SLOP = re.compile(r'^\s*(as an ai language model|as a large language model)', re.I)


def lang_ok(t):
    l = LET.findall(t)
    if len(l) < 3: return True
    return (len(LAT.findall(t)) + len(CJK.findall(t))) / len(l) >= 0.9


def loops(t):
    w = t.split(); g = [' '.join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    if g and len(set(g)) < 0.6 * len(g): return True
    L = [x.strip() for x in t.split('\n') if len(x.strip()) > 20]
    return len(L) >= 6 and len(set(L)) < 0.7 * len(L)


def norm_msgs(ms):
    out = []
    for m in ms:
        r = m.get('role') or m.get('from'); c = m.get('content') if 'content' in m else m.get('value')
        r = {'human': 'user', 'gpt': 'assistant', 'prompter': 'user'}.get(r, r)
        if r not in ('system', 'user', 'assistant') or not isinstance(c, str): return None
        out.append({'role': r, 'content': c.strip()})
    return out


def check_sft(ms, st):
    if not ms or ms[-1]['role'] != 'assistant': st['bad_roles'] += 1; return False
    body = [m for m in ms if m['role'] != 'system']
    if any(a['role'] == b['role'] for a, b in zip(body, body[1:])) or body[0]['role'] != 'user': st['bad_roles'] += 1; return False
    if sum(len(m['content']) for m in ms) > 14000: st['too_long'] += 1; return False
    for m in ms:
        if m['role'] == 'assistant':
            if not 2 <= len(m['content']) <= 12000: st['reply_len'] += 1; return False
            if loops(m['content']): st['loops'] += 1; return False
            if SLOP.search(m['content']): st['slop'] += 1; return False
    if not all(lang_ok(m['content']) for m in ms): st['lang'] += 1; return False
    return True


def rows(pattern):
    for f in sorted(glob.glob(pattern, recursive=True)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=4096):
            yield from b.to_pylist()


def first_user(ms):
    u = next((m['content'] for m in ms if m['role'] == 'user'), '')
    return hashlib.md5(re.sub(r'\s+', ' ', u.lower()).strip()[:2000].encode()).hexdigest()


def write_sft(name, it):
    st = collections.Counter(); seen = set(); n = 0
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for rid, src, ms in it:
            st['in'] += 1; ms = norm_msgs(ms) if ms is not None else None
            if ms is None: st['bad_roles'] += 1; continue
            if not check_sft(ms, st): continue
            h = first_user(ms)
            if h in seen: st['dup'] += 1; continue
            seen.add(h); f.write(json.dumps({'id': rid, 'src': src, 'messages': ms}, ensure_ascii=False) + '\n'); n += 1
    st['kept'] = n; print('CLEAN', name, json.dumps(dict(st)), flush=True); return st


def write_pref(name, it):
    st = collections.Counter(); seen = set(); n = 0
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for rid, src, prompt, ch, rj in it:
            st['in'] += 1; prompt = norm_msgs(prompt) if prompt else None
            if not prompt or prompt[-1]['role'] != 'user' or not isinstance(ch, str) or not isinstance(rj, str): st['bad_roles'] += 1; continue
            if ch.strip() == rj.strip(): st['same'] += 1; continue
            if not check_sft(prompt + [{'role': 'assistant', 'content': ch.strip()}], st): continue
            h = first_user(prompt)
            if h in seen: st['dup'] += 1; continue
            seen.add(h); f.write(json.dumps({'id': rid, 'src': src, 'messages': prompt, 'chosen': ch.strip(), 'rejected': rj.strip()}, ensure_ascii=False) + '\n'); n += 1
    st['kept'] = n; print('CLEAN', name, json.dumps(dict(st)), flush=True); return st


def split_pref(r):
    c, j = r.get('chosen'), r.get('rejected')
    if isinstance(c, list) and isinstance(j, list) and c and j:
        return c[:-1], c[-1].get('content'), j[-1].get('content')
    return None, None, None


S = {}
S['tulu3_sft'] = write_sft('tulu3_sft', ((r.get('id'), 'tulu3:' + str(r.get('source')), r['messages']) for r in rows(f'{RAW}/allenai__tulu-3-sft-mixture/data/*.parquet')))
S['smoltalk'] = write_sft('smoltalk', ((None, 'smoltalk:' + str(r.get('source')), r['messages']) for r in rows(f'{RAW}/HuggingFaceTB__smoltalk/data/all/train-*.parquet')))
# oasst2: rebuild the best-ranked thread per root (ready-made trees are not in the parquet; use parent links)
oa = list(rows(f'{RAW}/OpenAssistant__oasst2/data/train-*.parquet'))
by = {r['message_id']: r for r in oa}; kids = collections.defaultdict(list)
for r in oa:
    if r.get('parent_id'): kids[r['parent_id']].append(r)
def thread(r):
    ms = [{'role': 'user' if r['role'] == 'prompter' else 'assistant', 'content': r['text']}]
    while kids.get(r['message_id']):
        c = sorted(kids[r['message_id']], key=lambda x: (x.get('rank') is None, x.get('rank') or 0))[0]; r = c
        ms.append({'role': 'user' if r['role'] == 'prompter' else 'assistant', 'content': r['text']})
    while ms and ms[-1]['role'] != 'assistant': ms.pop()
    return ms
S['oasst2'] = write_sft('oasst2', ((r['message_id'], 'oasst2:' + str(r.get('lang')), thread(r)) for r in oa if not r.get('parent_id') and r.get('lang') in ('en', 'zh')))
S['tulu3_pref'] = write_pref('tulu3_pref', ((r.get('id'), 'tulu3pref:' + str(r.get('source')), *split_pref(r)) for r in rows(f'{RAW}/allenai__llama-3.1-tulu-3-8b-preference-mixture/data/*.parquet')))
S['ultrafeedback'] = write_pref('ultrafeedback', ((r.get('prompt_id'), 'ultrafeedback', *split_pref(r)) for r in rows(f'{RAW}/HuggingFaceH4__ultrafeedback_binarized/data/train_prefs*.parquet')))
S['skywork_pref'] = write_pref('skywork_pref', ((None, 'skywork80k', *split_pref(r)) for r in rows(f'{RAW}/Skywork__Skywork-Reward-Preference-80K-v0.2/**/*.parquet')))
S['openmath_cot'] = write_sft('openmath_cot', ((None, 'omr:' + str(r.get('problem_source')), [{'role': 'user', 'content': r['problem']}, {'role': 'assistant', 'content': r['generated_solution']}])
                                                for r in rows(f'{RAW}/nvidia__OpenMathReasoning/data/cot-*.parquet') if r.get('generated_solution')))
S['opencode_r'] = write_sft('opencode_r', ((r.get('id'), 'ocr:' + str(r.get('source')), [{'role': 'user', 'content': r['input']}, {'role': 'assistant', 'content': r['output']}])
                                           for r in rows(f'{RAW}/nvidia__OpenCodeReasoning/split_0/*.parquet') if r.get('output')))
json.dump({k: dict(v) for k, v in S.items()}, open(f'{OUT}/stats.json', 'w'), indent=1)
print('CLEAN_ALL_DONE', flush=True)
