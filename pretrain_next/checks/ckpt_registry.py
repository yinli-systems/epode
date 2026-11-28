#!/usr/bin/env python3
"""Checkpoint hash registry (CPU). One jsonl line per registered checkpoint; nothing is ever rewritten.

Background: an export labeled canto_base_v1 was really an APO checkpoint. From now on a name means one sha256, and the
stage recorded by the trainer (train_text13_next writes step_*.pt.meta.json with KF_STAGE) must agree with the stage the
name claims. Naming rule (README_zh.md section 5): <model>_<stage>_<step or recipe>[_<variant>], e.g.
flagship15b6_s1_stable_step0400000, flagship15b6_s3_anneal_final, flagship15b6_soup_a50b50, flagship15b6_sft1.

usage: ckpt_registry.py add REG NAME PATH --stage STAGE [--parents A,B] [--note TEXT]
       ckpt_registry.py verify REG NAME [PATH]        (re-hash and compare)
       ckpt_registry.py show REG [NAME]
"""
import argparse, hashlib, json, os, sys, time

STAGES = ('s1_stable', 's2_mid', 's3_anneal', 'soup', 'export', 'sft', 'dpo', 'rl', 'merge')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def load(reg):
    return [json.loads(l) for l in open(reg) if l.strip()] if os.path.exists(reg) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('add', 'verify', 'show')); ap.add_argument('reg'); ap.add_argument('name', nargs='?'); ap.add_argument('path', nargs='?')
    ap.add_argument('--stage', default=''); ap.add_argument('--parents', default=''); ap.add_argument('--note', default='')
    a = ap.parse_args()
    rows = load(a.reg); by = {r['name']: r for r in rows}
    if a.cmd == 'show':
        for r in rows:
            if not a.name or r['name'] == a.name: print(json.dumps(r, ensure_ascii=False))
        return
    if a.cmd == 'verify':
        r = by.get(a.name)
        if not r: sys.exit(f'REGISTRY FAIL {a.name} not registered')
        h = sha256(a.path or r['path'])
        print('REGISTRY', 'OK' if h == r['sha256'] else 'FAIL', a.name, h[:16], 'registered', r['sha256'][:16]); sys.exit(0 if h == r['sha256'] else 1)
    if a.stage not in STAGES: sys.exit(f'REGISTRY FAIL --stage must be one of {STAGES}')
    if a.stage.split('_')[0] not in a.name and a.stage not in a.name:
        sys.exit(f'REGISTRY FAIL name {a.name!r} does not contain its stage {a.stage!r} (naming rule <model>_<stage>_...)')
    meta_p = a.path + '.meta.json'
    if os.path.exists(meta_p):
        st = json.load(open(meta_p)).get('stage', '')
        if st and not st.endswith(a.stage):
            sys.exit(f'REGISTRY FAIL trainer recorded stage {st!r} for {a.path}, not {a.stage!r} (mislabel)')
    for p in filter(None, a.parents.split(',')):
        if p not in by: sys.exit(f'REGISTRY FAIL parent {p} not registered')
    h = sha256(a.path)
    if a.name in by:
        if by[a.name]['sha256'] == h: print('REGISTRY OK already registered', a.name); return
        sys.exit(f'REGISTRY FAIL {a.name} already registered with another sha256 - choose a new name')
    dup = [r['name'] for r in rows if r['sha256'] == h]
    r = dict(name=a.name, sha256=h, size=os.path.getsize(a.path), path=os.path.abspath(a.path), stage=a.stage,
             parents=list(filter(None, a.parents.split(','))), note=a.note, same_bytes_as=dup, time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with open(a.reg, 'a') as f:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('REGISTRY OK added', a.name, h[:16], ('(same bytes as ' + ','.join(dup) + ')') if dup else '')


if __name__ == '__main__':
    main()
