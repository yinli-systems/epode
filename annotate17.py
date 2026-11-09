#!/usr/bin/env python3
"""Document-level quality labels for every candidate 7B domain (v17): the training set for a document scorer and a
tight per-domain quality distribution (300 docs per domain: about +-5 points on a rate, vs +-9 at 120).

Per document, the label keeps the text and its exact location (reel file, start token, end token), so a scorer can be
trained on (text -> label) and every kept document can be traced back.
Rubrics (one JSON object per document):
  text   edu 0-5 (FineWeb-Edu scale), knowledge 0-5 (density of correct, reusable facts / explanations), factual_errors
         (count), junk (bool), style ('expository', 'narrative', 'qa', 'forum', 'commercial', 'list', 'code', 'other')
  code   edu 0-5, correctness 0-3 (0 broken ... 3 clearly correct), junk, documented (bool)
  math   deepseek-reasoner re-solves every problem: problems, wrong, ill_posed, edu 0-5, junk
Sampling: documents are drawn uniformly by token mass across the domain's reel files (same as training would see);
truncated to 6000 characters for text/code, 12000 for math (whole worked solutions).
Key: file named by DEEPSEEK_KEY_FILE (default /root/.deepseek_key); never printed.
usage: annotate17.py --domains d1:kind,d2:kind,... --out DIR [--n 300] [--workers 32]
"""
import argparse, concurrent.futures as cf, glob, json, os, random, re, sys, time
import numpy as np
import requests
from tokenizers import Tokenizer

ROOTS = ['/opt/data16/reels', '/opt/data14/reels', '/opt/data14/reels15', '/opt/data13/reels',
         '/opt/keyframe-v12-20261106/reels', '/opt/keyframe-v12-20261106/reels_f']
P = {
 'text': 'You are a strict data curator for pretraining a language model. Read the document and reply with JSON only:\n'
         '{"edu": <0-5 educational value: 0 none/spam, 1 little, 2 basic but disorganised, 3 coherent and useful for teaching, '
         '4 highly educational and clear, 5 textbook quality>, '
         '"knowledge": <0-5 density of correct, reusable facts, explanations or skills a model could learn>, '
         '"factual_errors": <count of clear factual or reasoning errors>, '
         '"junk": <true if mostly boilerplate, navigation, ads, SEO spam, machine garble, broken or auto-generated filler>, '
         '"style": "<one of expository, narrative, qa, forum, commercial, list, code, other>", "note": "<short reason>"}\n\nDOCUMENT:\n',
 'code': 'You are a strict curator of code for pretraining. Reply with JSON only:\n'
         '{"edu": <0-5 value for learning to program>, "correctness": <0 broken or wrong, 1 likely buggy, 2 plausibly correct, 3 clearly correct>, '
         '"junk": <true if boilerplate, data dump, minified, generated, license-only>, "documented": <true if it explains intent>, "note": "<short reason>"}\n\nDOCUMENT:\n',
 'math': 'Check the mathematics in this document carefully: re-solve every problem yourself and compare with its steps and final '
         'answers; also judge whether each problem statement is well-posed. Reply with JSON only:\n'
         '{"problems": <int>, "wrong": <int problems whose solution or final answer is wrong>, "ill_posed": <int>, '
         '"edu": <0-5 educational value>, "junk": <true if broken, garbled or boilerplate>, "note": "<short reason>"}\n\nDOCUMENT:\n'}


def root_of(dom):
    for r in ROOTS:
        if glob.glob(f'{r}/{dom}/*.u16'):
            return r
    return None


def sample(dom, n, tok, rng, maxc):
    r = root_of(dom); files = sorted(glob.glob(f'{r}/{dom}/*.u16')); sizes = [os.path.getsize(f) for f in files]; out = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        f = rng.choices(files, weights=sizes)[0]; m = np.memmap(f, dtype=np.uint16, mode='r')
        s = rng.randrange(len(m)); z = np.flatnonzero(m[s:s + 400000] == 0)
        if not len(z):
            continue
        s += int(z[0]) + 1; e = np.flatnonzero(m[s:s + 400000] == 0); e = s + (int(e[0]) if len(e) else min(400000, len(m) - s))
        if e - s < 30:
            continue
        out.append(dict(dom=dom, file=os.path.relpath(f, r), root=r, start=int(s), end=int(e), tokens=int(e - s),
                        text=tok.decode(m[s:min(e, s + 4000)].tolist())[:maxc]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--domains', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=300); ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    key = open(os.environ.get('DEEPSEEK_KEY_FILE', '/root/.deepseek_key')).read().strip()
    H = {'Authorization': f'Bearer {key}'}
    tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok/bpe49152.json'); os.makedirs(a.out, exist_ok=True)

    def ask(kind, text):
        model = 'deepseek-reasoner' if kind == 'math' else 'deepseek-chat'
        body = dict(model=model, max_tokens=16000 if kind == 'math' else 300, messages=[{'role': 'user', 'content': P[kind] + text}])
        if model == 'deepseek-chat':
            body.update(temperature=0, response_format={'type': 'json_object'})
        for i in range(5):
            try:
                r = requests.post('https://api.deepseek.com/chat/completions', headers=H, json=body, timeout=900)
                if r.status_code == 401:
                    sys.exit('API key rejected')
                if r.status_code == 429:
                    time.sleep(10 * (i + 1)); continue
                return json.loads(re.search(r'\{.*\}', r.json()['choices'][0]['message']['content'], re.S).group(0))
            except SystemExit:
                raise
            except Exception:
                time.sleep(2)
        return None

    for item in a.domains.split(','):
        dom, kind = item.split(':')
        dst = f'{a.out}/{dom}.jsonl'
        if os.path.exists(dst) and sum(1 for _ in open(dst)) >= a.n:
            continue
        if root_of(dom) is None:
            print('MISSING', dom, flush=True); continue
        docs = sample(dom, a.n, tok, random.Random(f'v17-{dom}'), 12000 if kind == 'math' else 6000)
        t0 = time.time()
        with cf.ThreadPoolExecutor(20 if kind == 'math' else a.workers) as ex:
            labels = list(ex.map(lambda d: ask(kind, d['text']), docs))
        with open(dst + '.tmp', 'w') as fh:
            for d, l in zip(docs, labels):
                fh.write(json.dumps(dict(d, kind=kind, label=l), ensure_ascii=False) + '\n')
        os.replace(dst + '.tmp', dst)
        ok = sum(1 for l in labels if isinstance(l, dict))
        print('ANNOTATED', dom, kind, len(docs), 'parsed', ok, round(time.time() - t0), 's', flush=True)
    print('ANNOTATE17_DONE', flush=True)


if __name__ == '__main__':
    main()
