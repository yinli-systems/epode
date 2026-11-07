#!/usr/bin/env python3
"""HumanEval outputs and pass/fail for one checkpoint, both prompt rules, to see why a model fails.
usage: he_debug14.py <ckpt> <n> <out.jsonl>"""
import json, re, sys, multiprocessing as mp
import keyframe_train_take5_v4 as K
import kf12_model as KF
import keyframe_extreme_backend as backend
import pt_exec
from eval_kf12 import generate, load, CODE

R = '/opt/keyframe-v12-20261106'


def main():
    ck, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    backend.configure_performance(True); backend.enable_fa4()
    tok = KF.load_tokenizer(f'{R}/tok/bpe49152.json')
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    model, c = load(ck, f'{R}/kf13_cfg.json')
    items = json.load(open(CODE))['humaneval'][:n]
    trim = lambda o: re.split(r'\n(?:if __name__|print\(|class |#)', o)[0]
    rows = []
    with K.Shadow(model).on():
        for rule in ('raw', 'rstrip'):
            pr = [i['prompt'].rstrip() if rule == 'rstrip' else i['prompt'] for i in items]
            outs = generate(model, c, enc, [[K.EOT] + enc(p) for p in pr], 384, '\ndef ', decode)
            lines = [json.dumps(dict(uid=i['task_id'], code=p + trim(o), tests=[i['test'] + f"\ncheck({i['entry_point']})", 'assert True', 'assert True'])) for o, i, p in zip(outs, items, pr)]
            with mp.get_context('spawn').Pool(8) as pool:
                res = pool.map(pt_exec.run, lines)
            for i, p, o, (_, s) in zip(items, pr, outs, res):
                rows.append(dict(rule=rule, task=i['task_id'], status=s, prompt_tail=p[-120:], out=o[:600]))
            print('RULE', rule, 'pass', sum(s == 'pass' for _, s in res), 'of', len(res), flush=True)
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
