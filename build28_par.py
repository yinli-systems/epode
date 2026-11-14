#!/usr/bin/env python3
"""Parallel finish of one build28.py domain on one pod (2026-11-14): the same per-file transform as build28.build(),
one process per source file. A file the sequential build already wrote is recomputed and compared, never rewritten.
usage: build28_par.py W DOMAIN:MODE one PATH     one source file -> <dst>/<name> + /opt/data28/out/_par_v8/<base>_<W>/<name>.json
       build28_par.py W DOMAIN:MODE merge LOG    stats and samples as build() writes them; 'V8 ...' and BUILD28_DONE appended to LOG
"""
import collections, glob, importlib.util, json, os, sys, time
import numpy as np
W, job, act = sys.argv[1], sys.argv[2], sys.argv[3]
domain, _, mode = job.partition(':')
rest = sys.argv[4:]; sys.argv = ['build28.py', W]
spec = importlib.util.spec_from_file_location('b28', '/opt/t18/stage_v8/build28.py'); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
base = domain[:-3] if domain.endswith('_v7') else domain
src = os.path.realpath(f'{b.ROOT}/{domain}'); dst = f'{b.OUT}/{base}_v8'; part = f'{b.OUT}/_par_v8/{base}_{W}'
os.makedirs(part, exist_ok=True); os.makedirs(dst, exist_ok=True)

if act == 'one':
    path = rest[0]; name = os.path.basename(path); fn = b.MODES[mode]; t0 = time.time()
    a = np.fromfile(path, dtype=np.uint16); st = collections.Counter(files=1); samples = []; keep = []; changed = False
    for s, e in b.docs_of(a):
        ids = a[s:e]; st['docs_in'] += 1; st['tokens_in'] += len(ids)
        new, tag = fn(ids); st[tag] += 1
        if tag != 'plain':
            changed = True
            if sum(1 for x in samples if x['tag'] == tag) < 5:
                samples.append(dict(tag=tag, before=b.dec(ids)[:1200], after=b.dec(new)[:1200] if new is not None else None))
        if new is not None and len(new): keep.append(new)
    out = f'{dst}/{name}'; have = os.path.lexists(out); st['existing'] = int(have)
    if not changed:
        st['files_linked'] += 1; st['tokens_out'] += len(a)
        if have: st['existing_ok'] = int(os.path.islink(out) and os.path.realpath(out) == os.path.realpath(path))
        else: os.symlink(path, out)
    else:
        arr = np.concatenate([x for d in keep for x in (np.zeros(1, np.uint16), np.asarray(d, np.uint16))] + [np.zeros(1, np.uint16)]) if keep else np.zeros(1, np.uint16)
        st['files_rewritten'] += 1; st['tokens_out'] += len(arr)
        if have: st['existing_ok'] = int(not os.path.islink(out) and np.array_equal(np.fromfile(out, dtype=np.uint16), arr))
        else: arr.tofile(out + '.tmp'); os.replace(out + '.tmp', out)
    json.dump(dict(st=st, samples=samples, seconds=round(time.time() - t0)), open(f'{part}/{name}.json.tmp', 'w'))
    os.replace(f'{part}/{name}.json.tmp', f'{part}/{name}.json')
    print('ONE', name, dict(st), flush=True)

elif act == 'merge':
    files = sorted(glob.glob(f'{src}/*.u16')); parts = [f'{part}/{os.path.basename(p)}.json' for p in files]
    miss = [p for p in parts if not os.path.exists(p)]
    if miss: raise SystemExit(f'PAR_FAIL missing per-file results: {miss}')
    R = [json.load(open(p)) for p in parts]
    bad = [os.path.basename(f) for f, r in zip(files, R) if r['st'].get('existing') and not r['st'].get('existing_ok')]
    if bad: raise SystemExit(f'PAR_FAIL an existing output differs from the recomputed one: {bad}')
    extra = sorted(set(os.listdir(dst)) - {os.path.basename(f) for f in files})
    if extra: raise SystemExit(f'PAR_FAIL unexpected files in {dst}: {extra}')
    st = collections.Counter(); samples = []
    for r in R:
        st.update(r['st'])
        for x in r['samples']:
            if sum(1 for y in samples if y['tag'] == x['tag']) < 5: samples.append(x)
    checked = st.pop('existing', 0), st.pop('existing_ok', 0)
    st['seconds'] = max(r['seconds'] for r in R)
    with open(f'{b.OUT}/_samples_v8/{base}_{W}.jsonl', 'w') as f:
        for x in samples: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    p = f'{b.OUT}/_stats_v8_{W}.json'; allst = json.load(open(p)) if os.path.exists(p) else {}
    allst[base] = dict(mode=mode, source=domain, parallel=True, **st); json.dump(allst, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)
    with open(rest[0], 'a') as f:
        f.write(f'PAR {domain}:{mode} {len(files)} files in parallel; {checked[0]} written earlier by the sequential build, {checked[1]} of them identical\n')
        f.write(f'V8 {domain}:{mode} {dict(st)}\nBUILD28_DONE\n')
    print('PAR_DONE', dict(st), flush=True)
