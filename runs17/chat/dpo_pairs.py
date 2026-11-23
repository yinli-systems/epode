#!/usr/bin/env python3
"""On-policy DPO pairs for Saga Chat (2026-11-22) from dpo_sample.py output.
Per prompt the candidates are the greedy reply + N sampled replies of the current chat model. A reply is GOOD if it passes every
constraint (ifg_check: lm-eval's IFEval classes for IFEval ids, open-instruct IFEvalG for IFTrain ids), is not truncated at the
1,536-token cap and does not loop (< 60% distinct 8-word windows); otherwise BAD.
Prompts with >= 1 good and >= 1 bad reply give one pair:
  chosen   the good reply with the best quality score = reward model (Skywork-Reward-V2, rm_server.py) - 3 x style penalty
  rejected the GREEDY reply if it is bad (IFEval decodes greedily: that is exactly the behaviour to push down), else a looping /
           truncated sample, else the bad sample with the best quality score (the most convincing failure).
Also written: NONE.jsonl = prompts where no reply passes (for teacher-written chosen replies later).
Stats: per source / per number of constraints / rejected kind / greedy pass rate (= a proxy for the policy's greedy IF accuracy).
--teacher TIF.jsonl (teacher_sft.py output): when no policy reply passes, the verified teacher reply for that prompt is the chosen
side (rejected = the policy's greedy reply), as in Tulu 3's mixed on/off-policy preference data.
usage: dpo_pairs.py 'SAMPLES_GLOB' PAIRS.jsonl [--rm http://127.0.0.1:8300] [--teacher TIF.jsonl]"""
import argparse, collections, glob, json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re
import ifg_check
LEAK = re.compile(r'request you need to repeat|do not say any(thing| words)', re.I)
from style_rules import penalty


def loops(t):
    w = t.split(); g = [' '.join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    return bool(g) and len(set(g)) < 0.6 * len(g)


def rm_scores(url, user, texts):
    convs = [[{'role': 'user', 'content': user}, {'role': 'assistant', 'content': t}] for t in texts]
    req = urllib.request.Request(url + '/score', data=json.dumps({'convs': convs}).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())['scores']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('samples'); ap.add_argument('out'); ap.add_argument('--rm', default='http://127.0.0.1:8300')
    ap.add_argument('--teacher', default='')
    a = ap.parse_args()
    TIF = {}
    if a.teacher:
        for l in open(a.teacher):
            t = json.loads(l); TIF[t['id'][4:]] = t['messages'][1]['content']
    st = collections.Counter(); by = collections.defaultdict(collections.Counter)
    fo = open(a.out, 'w'); fn = open(a.out.replace('.jsonl', '') + '.NONE.jsonl', 'w'); jobs = []
    for path in sorted(glob.glob(a.samples)):
        for l in open(path):
            r = json.loads(l); u = r['user']; nc = len(r['gt'][0]['instruction_id']); key = f"{r['src']}/n{nc}"
            # RLVR repeat_prompt ground truths whose prompt_to_repeat still contains the instruction sentence would reward
            # echoing the instruction (IFEval's prompt_to_repeat never contains it): seen leaking in Canto chat v0.3 replies
            if any(isinstance(k, dict) and LEAK.search(str(k.get('prompt_to_repeat') or '')) for k in r['gt'][0]['kwargs']):
                st['skip_repeat_leak'] += 1; continue
            cands = [dict(r['greedy'], kind='greedy')] + [dict(s, kind='sample') for s in r['samples']]
            for c in cands:
                c['loop'] = loops(c['text'])
                c['ok'] = all(ifg_check.check(c['text'], r['gt'], u)) and not c['truncated'] and not c['loop']
            st['prompts'] += 1; by[key]['prompts'] += 1
            st['greedy_pass'] += cands[0]['ok']; by[key]['greedy_pass'] += cands[0]['ok']
            st['greedy_loop_or_trunc'] += cands[0]['loop'] or cands[0]['truncated']
            good = [c for c in cands if c['ok']]; bad = [c for c in cands if not c['ok']]
            if not good and r['id'] in TIF and not cands[0]['ok']:
                g = cands[0]; kind = 'teacher_vs_greedy_' + ('loop' if g['loop'] or g['truncated'] else 'fail')
                st['pairs'] += 1; st[kind] += 1; by[key]['pairs'] += 1
                fo.write(json.dumps({'id': r['id'], 'src': r['src'], 'n_cons': nc, 'kind': kind, 'messages': [{'role': 'user', 'content': u}],
                                     'chosen': TIF[r['id']], 'rejected': g['text']}, ensure_ascii=False) + '\n')
                continue
            if not good:
                st['none_pass'] += 1; fn.write(json.dumps(dict({k: r[k] for k in ('id', 'src', 'user', 'gt')}, greedy=r['greedy']), ensure_ascii=False) + '\n'); continue
            if not bad:
                st['all_pass'] += 1; continue
            jobs.append((r, u, nc, key, cands, good, bad))
    # reward-model scoring: 32 concurrent requests (the server batches them); was one prompt at a time
    def score(job):
        r, u, nc, key, cands, good, bad = job
        seen = {}; [seen.setdefault(c['text'], c) for c in cands]; uc = list(seen.values())
        return job, seen, uc, rm_scores(a.rm, u, [c['text'] for c in uc])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(32) as ex:
        for done_i, (job, seen, uc, sc) in enumerate(ex.map(score, jobs)):
            r, u, nc, key, cands, good, bad = job
            for c, v in zip(uc, sc):
                c['score'] = v - 3.0 * penalty(u, c['text'], 'en', True)[0]
            for c in cands:
                c['score'] = seen[c['text']]['score']
            ch = max(good, key=lambda c: c['score'])
            if not cands[0]['ok']:
                rj = cands[0]; kind = 'greedy_' + ('loop' if rj['loop'] or rj['truncated'] else 'fail')
            else:
                lp = [c for c in bad if c['loop'] or c['truncated']]
                rj = lp[0] if lp else max(bad, key=lambda c: c['score']); kind = 'sample_' + ('loop' if lp else 'fail')
            st['pairs'] += 1; st[kind] += 1; by[key]['pairs'] += 1
            fo.write(json.dumps({'id': r['id'], 'src': r['src'], 'n_cons': nc, 'kind': kind,
                                 'messages': [{'role': 'user', 'content': u}], 'chosen': ch['text'], 'rejected': rj['text'],
                                 'chosen_score': round(ch['score'], 3), 'rejected_score': round(rj['score'], 3)}, ensure_ascii=False) + '\n')
            if done_i % 2000 == 0:
                print('DPO_PAIRS progress', done_i, len(jobs), flush=True)
    print('DPO_PAIRS', json.dumps(dict(st)), flush=True)
    for k in sorted(by):
        b = by[k]; print('DPO_PAIRS_BY', k, b['prompts'], 'greedy_pass', round(100 * b['greedy_pass'] / max(1, b['prompts']), 1), 'pairs', b['pairs'])


if __name__ == '__main__':
    main()
