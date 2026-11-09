#!/usr/bin/env python3
"""Second audit round for the domains the first round could not settle.

math   deepseek-reasoner re-solves the problems in N sampled docs per math domain (finemath13 as reference); the first
       round used deepseek-chat without reasoning, which is not reliable on competition problems.
swe    N docs per SWE domain sampled WHOLE (the first round cut every doc at 2500 tokens, so long trajectories looked
       "incomplete"); judged by deepseek-chat on up to 120000 characters.
Key: file named by DEEPSEEK_KEY_FILE (default /root/.deepseek_key); never printed.
usage: judge16b.py --out OUT.json [--n 40]
"""
import argparse, concurrent.futures as cf, glob, json, os, random, re, sys
import numpy as np
import requests
from tokenizers import Tokenizer

MATH = {'msol16_sol': '/opt/data16/reels', 'msol16_gsm': '/opt/data16/reels', 'msol16_r1': '/opt/data16/reels',
        'nccmath16': '/opt/data16/reels', 'dmath16': '/opt/data16/reels', 'finemath13': '/opt/data13/reels',
        'crane_math': '/opt/data14/reels', 'tiny_math': '/opt/data14/reels', 'mathsyn13': '/opt/data13/reels',
        'swallow_math_qa': '/opt/keyframe-v12-20261106/reels', 'msol16o_gsm': '/opt/data16/reels', 'msol16o_sol': '/opt/data16/reels',
        'infimath13': '/opt/data13/reels', 'megamath13': '/opt/data13/reels', 'mega_math': '/opt/data14/reels', 'omr_reason': '/opt/data14/reels', 'math15_r1': '/opt/data14/reels15'}
SWE = ['swe16', 'swe16_traj', 'swe16_agentless']
PM = ('Check the mathematics in this document carefully: re-solve every problem yourself and compare with its steps and '
      'final answers. Also say whether the problem statement itself is well-posed. Reply with JSON only:\n'
      '{"problems": <int>, "wrong": <int problems whose solution or final answer is wrong>, "ill_posed": <int>, '
      '"note": "<short reason>"}\n\nDOCUMENT:\n')
PS = ('You audit software-engineering pretraining data (GitHub issue with a patch and tests, an Agentless localization or '
      'repair step, or a full agent trajectory). Read the WHOLE document. Reply with JSON only:\n'
      '{"plausible_fix": <true if the final code change or answer plausibly resolves the issue>, "coherent": <true/false>, '
      '"complete": <true if it reaches a final patch/answer>, "edu": <0-5 value for learning to fix real bugs>, '
      '"filler_fraction": <0-1 share of the text that is low-value (huge file listings, repeated tool output, boilerplate)>, '
      '"note": "<short reason>"}\n\nDOCUMENT:\n')


def docs(root, dom, n, full, tok, rng):
    files = sorted(glob.glob(f'{root}/{dom}/*.u16')); sizes = [os.path.getsize(f) for f in files]; out = []
    while len(out) < n:
        f = rng.choices(files, weights=sizes)[0]; m = np.memmap(f, dtype=np.uint16, mode='r')
        s = rng.randrange(len(m)); z = np.flatnonzero(m[s:s + 400000] == 0)
        if not len(z):
            continue
        s += int(z[0]) + 1; e = np.flatnonzero(m[s:s + 400000] == 0); e = s + (int(e[0]) if len(e) else 400000)
        if e - s < 20:
            continue
        t = tok.decode(m[s:e if full else min(e, s + 4000)].tolist())
        out.append(dict(tokens=int(e - s), text=t[:120000] if full else t[:12000]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    key = open(os.environ.get('DEEPSEEK_KEY_FILE', '/root/.deepseek_key')).read().strip()
    H = {'Authorization': f'Bearer {key}'}
    tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok/bpe49152.json'); rng = random.Random(1610)

    def ask(model, prompt, text, mt):
        body = dict(model=model, max_tokens=mt, messages=[{'role': 'user', 'content': prompt + text}])
        if model == 'deepseek-chat':
            body.update(temperature=0, response_format={'type': 'json_object'})
        for _ in range(4):
            try:
                r = requests.post('https://api.deepseek.com/chat/completions', headers=H, json=body, timeout=900)
                c = r.json()['choices'][0]['message']['content']
                return json.loads(re.search(r'\{.*\}', c, re.S).group(0))
            except Exception:
                continue
        return None

    rep = json.load(open(a.out)) if os.path.exists(a.out) else {}
    jobs = [('math', d, MATH[d]) for d in MATH] + [('swe', d, '/opt/data16/reels') for d in SWE]
    for kind, dom, root in jobs:
        if dom in rep:
            continue
        ds = docs(root, dom, a.n, kind == 'swe', tok, rng)
        with cf.ThreadPoolExecutor(20) as ex:
            if kind == 'math':
                rs = list(ex.map(lambda d: ask('deepseek-reasoner', PM, d['text'], 16000), ds))
            else:
                rs = list(ex.map(lambda d: ask('deepseek-chat', PS, d['text'], 500), ds))
        ok = [(d, r) for d, r in zip(ds, rs) if isinstance(r, dict)]
        num = lambda k: [float(r.get(k) or 0) for _, r in ok if isinstance(r.get(k) or 0, (int, float))]
        row = dict(kind=kind, n=len(ds), parsed=len(ok), mean_tokens=round(float(np.mean([d['tokens'] for d in ds]))))
        if kind == 'math':
            p, w, il = num('problems'), num('wrong'), num('ill_posed')
            row.update(problem_error_rate=round(100 * sum(w) / max(1, sum(p)), 1), ill_posed_rate=round(100 * sum(il) / max(1, sum(p)), 1),
                       docs_with_wrong=round(100 * sum(1 for x in w if x > 0) / max(1, len(ok)), 1))
        else:
            for k in ('plausible_fix', 'coherent', 'complete'):
                row[k] = round(100 * sum(1 for _, r in ok if r.get(k) is True) / max(1, len(ok)), 1)
            row.update(edu_mean=round(float(np.mean(num('edu'))), 2), filler=round(float(np.mean(num('filler_fraction'))), 2))
        row['notes'] = [r.get('note') for _, r in ok][:12]
        rep[dom] = row
        print('JUDGE2', dom, json.dumps({k: v for k, v in row.items() if k != 'notes'}), flush=True)
        json.dump(rep, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('JUDGE16B_DONE', flush=True)


if __name__ == '__main__':
    main()
