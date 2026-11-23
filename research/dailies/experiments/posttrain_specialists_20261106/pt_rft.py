#!/usr/bin/env python3
"""Rejection-sampled short math solutions from the base model itself.

Small models learn poorly from long traces written by far stronger teachers, and the math pool is 91% over 1024 tokens.
So the model solves each problem several times; only solutions reaching the reference answer within the length cap are
kept, at most two per problem and shortest first. The sampling hint is removed from the training prompt.
A correct final answer does not prove the reasoning is correct.
"""
import argparse, json, random, re, sys, time
import torch
sys.path.insert(0, '/opt/omni-tide-20261102/specialist_smoke_20261106')
from verified_mkc import same_math_answer
import unibench_fast as UF

HINT = '\nReason step by step, briefly, and put the final answer in \\boxed{}.\nAnswer:'
BAD = re.compile(r'(.{24,}?)\1{3,}', re.S)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--input', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--problems', type=int, default=36000); ap.add_argument('--k', type=int, default=4); ap.add_argument('--max-new', type=int, default=640); ap.add_argument('--keep', type=int, default=2)
    ap.add_argument('--chunk', type=int, default=4000)
    a = ap.parse_args()
    seen, problems = set(), []
    for line in open(a.input):
        r = json.loads(line)
        key = ' '.join(r['prompt'].lower().split())
        if key not in seen and r.get('final_answer') not in (None, ''):
            seen.add(key); problems.append(r)
    random.Random(3).shuffle(problems)
    problems = problems[:a.problems]
    print('PROBLEMS', len(problems), flush=True)
    torch.backends.cuda.enable_cudnn_sdp(False)   # no cuDNN engine for these shapes on B300
    model = UF.Native(a.base, 128, 524288)
    gen = torch.Generator('cuda').manual_seed(5)
    kept = solved = sampled = correct = 0
    t0 = time.time()
    with open(a.out, 'w') as sink:
        for s in range(0, len(problems), a.chunk):
            part = problems[s:s + a.chunk]
            prompts = ['Question: ' + r['prompt'].strip() + HINT for r in part for _ in range(a.k)]
            outs = model.generate(prompts, ['\nQuestion:', '<|endoftext|>'], a.max_new, top_k=40, temperature=.8, generator=gen)
            for i, r in enumerate(part):
                good = []
                for o in outs[i * a.k:(i + 1) * a.k]:
                    sampled += 1
                    o = o.strip()
                    if '\\boxed' in o and not BAD.search(o) and same_math_answer(o, str(r['final_answer'])):
                        correct += 1
                        if o not in good:
                            good.append(o)
                solved += bool(good)
                for j, o in enumerate(sorted(good, key=len)[:a.keep]):
                    sink.write(json.dumps(dict(uid=f"{r['uid']}:rft{j}", task='math', source='rft/' + str(r.get('source')), tier=3, prompt=r['prompt'], response=o,
                                               final_answer=r['final_answer'], ntok=len(o) // 3), ensure_ascii=False) + '\n'); kept += 1
            sink.flush()
            print('RFT', s + len(part), 'solved', solved, 'correct_rate', round(correct / sampled, 3), 'kept', kept, round(time.time() - t0), 's', flush=True)
    print('RFT_DONE', dict(problems=len(problems), solved=solved, kept=kept, correct_rate=round(correct / sampled, 4)), flush=True)


if __name__ == '__main__':
    main()
