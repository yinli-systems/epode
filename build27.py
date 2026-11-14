#!/usr/bin/env python3
"""Reading-comprehension and educational sets (2026-11-14), audited on 30 items each (reports/data_audit_v25.md):
  rc_hotpot27   HotpotQA distractor train: 10 paragraphs, question, the human-annotated supporting sentences (with their
                paragraph title, so "It"/"He" resolve) as "Relevant facts", then the answer. Malformed questions dropped.
  rc_orca27     SlimOrca, passage-based items only (prompt >= 600 chars), answers with an explanation (>= 80 chars) and
                without step-template filler ("Step 1:", "step-by-step", "As an AI").
  rc_narr27     NarrativeQA train: plot summary + its human questions/answers; mojibake repaired; empty answers dropped.
  rc_dream27    DREAM train dialogues with their questions.
  rc_c327       C3 train (Chinese); options reshuffled per question (seeded) so key letters are balanced.
  fwedu4_27     FineWeb-Edu-dedup documents with int_score >= 4 from files the run has not used (fwedu13 took every 5th
                file); short boilerplate lines (copyright, click here, subscribe, share, hashtags, ...) removed; < 500 chars dropped.
CosmosQA was rejected (20% wrong or ambiguous keys, "None of the above" artefact).
Every document passes data19's 13-token decontamination (Decon65 index + decon18 sets + RACE test/validation).
RC sets go to worker 0 or 1 by the parity of their text hash; fwedu4 is built per pod from that pod's own files.
usage: KF19_ROOT=/opt/data27 build27.py rc            (pod M: all RC sets, both halves)
       KF19_ROOT=/opt/data27 build27.py edu <w> <files>  (one pod: its own FineWeb-Edu files, e.g. "1,6,11")"""
import glob, hashlib, json, os, random, re, sys, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import data19 as D
import pyarrow.parquet as pq
R = '/opt/data27/raw'; rng = random.Random(27)

def writers(name, decon, ks=(0, 1)):
    W = {}
    for k in ks:
        w = D.Writer(name, decon); w.dir = f'{D.OUT}/w{k}/{name}'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    return W
def route(W, text):
    k = hashlib.md5(text.encode()).digest()[0] & 1
    (W[k] if k in W else next(iter(W.values()))).add(text)
def close(name, W, extra=None):
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    json.dump(dict(out, **(extra or {})), open(f'{D.OUT}/_stats27_{name}.json', 'w'), indent=1)
    print('DOMAIN', name, json.dumps(out), json.dumps(extra or {}), flush=True)
def rows(pattern, cols=None):
    for f in sorted(glob.glob(pattern)):
        yield from pq.read_table(f, columns=cols).to_pylist()

SUSPECT = re.compile('[âÃÂĂ]')
def fix_moji(t):
    if not SUSPECT.search(t): return t
    for enc in ('cp1252', 'latin-1', 'cp1250'):
        try:
            u = t.encode(enc).decode('utf-8')
            if len(SUSPECT.findall(u)) < len(SUSPECT.findall(t)): return u
        except Exception:
            pass
    return t

def hotpot(decon):
    W = writers('rc_hotpot27', decon); bad = 0
    for r in rows(f'{R}/hotpotqa__hotpot_qa/distractor/train-*.parquet'):
        q = r['question'].strip()
        if not q or q[0].islower() or re.search(r"\{'|\(\s*\)", q): bad += 1; continue
        ctx = r['context']; paras = {t: s for t, s in zip(ctx['title'], ctx['sentences'])}; sf = r['supporting_facts']; ev = []
        for t, i in zip(sf['title'], sf['sent_id']):
            if t in paras and i < len(paras[t]): ev.append(f'{t}: {paras[t][i].strip()}')
        if len(ev) < 2: bad += 1; continue
        body = '\n\n'.join(f'{t}\n' + ''.join(s).strip() for t, s in paras.items())
        route(W, f"{body}\n\nQuestion: {q}\nRelevant facts:\n" + '\n'.join(f'- {e}' for e in ev) + f"\nAnswer: {r['answer'].strip()}")
    close('rc_hotpot27', W, dict(dropped_malformed=bad))

FILLER = re.compile(r"(?i)\bstep\s*\d\s*[:.]|step-by-step|step by step|\bas an ai\b|i'?m sorry|^\s*sure[,!.]|^\s*certainly[,!.]")
def orca(decon):
    W = writers('rc_orca27', decon); c = {'kept': 0, 'short_prompt': 0, 'short_answer': 0, 'filler': 0}
    for line in open(glob.glob(f'{R}/Open-Orca__SlimOrca/*.jsonl')[0]):
        m = {x['from']: x['value'] for x in json.loads(line)['conversations']}
        h, g = m.get('human', '').strip(), m.get('gpt', '').strip()
        if len(h) < 600: c['short_prompt'] += 1; continue
        if len(g) < 80: c['short_answer'] += 1; continue
        if FILLER.search(g): c['filler'] += 1; continue
        route(W, f'{h}\n\n{g}'); c['kept'] += 1
    close('rc_orca27', W, c)

def narr(decon):
    W = writers('rc_narr27', decon); by = {}
    for r in rows(f'{R}/deepmind__narrativeqa/data/train-*.parquet', ['document', 'question', 'answers']):
        d = r['document']; by.setdefault(d['id'], [d['summary']['text'], []])
        a = (r['answers'][0]['text'] if r['answers'] else '').strip()
        if a: by[d['id']][1].append((r['question']['text'].strip(), a))
    for k, (s, qa) in by.items():
        if qa: route(W, fix_moji(s.strip()) + '\n\nQuestions about the story:\n' + '\n'.join(f'Q: {fix_moji(q)}\nA: {fix_moji(a)}' for q, a in qa))
    close('rc_narr27', W, dict(summaries=len(by)))

def dream(decon):
    W = writers('rc_dream27', decon); bad = 0
    for r in rows(f'{R}/dataset-org__dream/plain_text/train/*.parquet'):
        ch, a = r['choice'], r['answer']
        if a not in ch: bad += 1; continue
        route(W, '\n'.join(r['dialogue']) + f"\nQuestion: {r['question']}\n" + '\n'.join(f'{"ABC"[i]}. {c}' for i, c in enumerate(ch)) + f"\nAnswer: {'ABC'[ch.index(a)]}")
    close('rc_dream27', W, dict(dropped=bad))

def c3(decon):
    W = writers('rc_c327', decon); letters = {}
    for r in rows(f'{R}/dataset-org__c3/*/train-*.parquet'):
        q = r['questions']; parts = []
        for i in range(len(q['question'])):
            ch, a = list(q['choice'][i]), q['answer'][i]
            if a not in ch or len(ch) > 4: continue
            rng.shuffle(ch); L = 'ABCD'[ch.index(a)]; letters[L] = letters.get(L, 0) + 1
            parts.append(f"问题：{q['question'][i]}\n" + '\n'.join(f'{"ABCD"[j]}. {c}' for j, c in enumerate(ch)) + f"\n答案：{L}")
        if parts: route(W, '\n'.join(r['documents']) + '\n\n' + '\n\n'.join(parts))
    close('rc_c327', W, dict(key_letters=letters))

BOIL = re.compile(r"(?i)(©|copyright|all rights reserved|click here|subscribe|sign up|log ?in|share this|follow us|"
                  r"related (articles|posts|stories)|read more|learn more|advertis|cookie|privacy policy|terms of (use|service)|"
                  r"review date|^source:|^photo:|^image:|^credit:|^tags?:|^#\w)")
def edu(decon, w, files):
    from huggingface_hub import hf_hub_download, list_repo_files
    TOK = open('/root/.kf_hf_token').read().strip() if os.path.exists('/root/.kf_hf_token') else None   # public repo
    allf = sorted(f for f in list_repo_files('HuggingFaceTB/smollm-corpus', repo_type='dataset', token=TOK) if f.startswith('fineweb-edu-dedup/'))
    used = set(allf[::5])                                   # fwedu13 = every 5th file (dl13.py)
    W = writers('fwedu4_27', decon, ks=(w,)); c = {'files': 0, 'docs_in': 0, 'score4': 0, 'kept': 0, 'short': 0, 'lines_removed': 0}
    for i in files:
        f = allf[i]
        if f in used: print('SKIP used by fwedu13', f, flush=True); continue
        p = hf_hub_download('HuggingFaceTB/smollm-corpus', f, repo_type='dataset', token=TOK, local_dir='/opt/data27/tmp')
        for r in (x for b in pq.ParquetFile(p).iter_batches(batch_size=20000, columns=['text', 'metadata']) for x in b.to_pylist()):
            c['docs_in'] += 1; s = (r.get('metadata') or {}).get('int_score')
            if s is None or s < 4: continue
            c['score4'] += 1; keep = []
            for line in r['text'].split('\n'):
                if len(line) < 120 and BOIL.search(line.strip()): c['lines_removed'] += 1; continue
                keep.append(line)
            t = re.sub(r'\n{3,}', '\n\n', '\n'.join(keep)).strip()
            if len(t) < 500: c['short'] += 1; continue
            W[w].add(t); c['kept'] += 1
        os.remove(p); c['files'] += 1                          # temporary download of this run, removed after use
        print('EDU file', i, f, json.dumps(c), time.strftime('%H:%M:%S'), flush=True)
    close(f'fwedu4_27_w{w}', W, c)

if __name__ == '__main__':
    decon = D.Decon()
    if sys.argv[1] == 'rc':
        for fn in (dream, c3, narr, hotpot, orca): fn(decon)
    else:
        edu(decon, int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')])
    print('BUILD27_DONE', flush=True)
