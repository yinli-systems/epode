#!/usr/bin/env python3
"""Sequence-level distillation data for the 500M text model. The teacher uses another tokenizer, so logit distillation is out.

coder: the coder specialist writes solutions; only code passing every test is kept.
math:  rejection-sampled solutions are reused.
chat:  selected responses are reused.
Writes `Question/Answer` documents for build_reels_v12.py.
"""
import argparse, json, multiprocessing as mp, random, sys, time
import torch
sys.path.insert(0, '/opt/omni-tide-20261102/specialist_smoke_20261106')
from verified_mkc import CODE_FENCE
import unibench_fast as UF
import pt_exec


def doc(prompt, answer):
    return json.dumps(dict(text='Question: ' + prompt.strip() + '\nAnswer: ' + answer.strip()), ensure_ascii=False) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--coder', required=True); ap.add_argument('--root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=120000); ap.add_argument('--k', type=int, default=2); ap.add_argument('--chunk', type=int, default=4000)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f'{a.root}/coder.score.uids.jsonl')]
    rows = [r for r in rows if r.get('tests')]
    random.Random(4).shuffle(rows); rows = rows[:a.n]
    torch.backends.cuda.enable_cudnn_sdp(False)   # no cuDNN engine for these shapes on B300
    model = UF.Native(a.coder, 128, 524288)
    g = torch.Generator('cuda').manual_seed(9)
    kept = seen = 0
    t0 = time.time()
    with open(a.out, 'w') as sink, mp.get_context('spawn').Pool(16) as pool:
        for path in (f'{a.root}/math_rft.jsonl',):
            for l in open(path):
                r = json.loads(l); sink.write(doc(r['prompt'], r['response']))
        for s in range(0, len(rows), a.chunk):
            part = rows[s:s + a.chunk]
            outs = model.generate(['Question: ' + r['prompt'].strip() + '\nAnswer:' for r in part for _ in range(a.k)], ['\nQuestion:'], 640, top_k=40, temperature=.7, generator=g)
            jobs = []
            for i, r in enumerate(part):
                for o in outs[i * a.k:(i + 1) * a.k]:
                    b = CODE_FENCE.findall(o)
                    jobs.append((r, o, json.dumps(dict(uid=r['uid'], code=b[-1] if b else '', tests=r['tests']))))
            res = pool.map(pt_exec.run, [j[2] for j in jobs], chunksize=8)
            done = set()
            for (r, o, _), (_, st) in zip(jobs, res):
                seen += 1
                if st == 'pass' and r['uid'] not in done:
                    done.add(r['uid']); sink.write(doc(r['prompt'], o)); kept += 1
            sink.flush()
            print('KD', s + len(part), 'pass_rate', round(kept / max(1, seen), 3), 'kept', kept, round(time.time() - t0), 's', flush=True)
    print('KD_DONE', kept, flush=True)


if __name__ == '__main__':
    main()
