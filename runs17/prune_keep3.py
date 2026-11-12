#!/usr/bin/env python3
"""Keep only the newest N checkpoints of the 7B run on THIS pod.

keep7b.py already keeps the newest 3 in runs7b/main. Every attach or restart, however, moves the joiner's checkpoints to
runs7b/pre_attach_<nonce>/, which nothing cleaned up (515 GB on pod M on 2026-11-12). This pruner looks at main AND all
pre_attach folders together, ranks complete checkpoints by step (newest first; for the same step the copy in main counts)
and deletes every one beyond the newest N. /workspace backups are never touched.

Deletes nothing unless all hold (otherwise it logs "held" with the reason):
  - at least N complete checkpoints (no .tmp, at least 40 GB) exist here, so the newest N are really on disk
  - keep7b.log of this pod reports a verified /workspace backup (backup_ok, or pruned with verified_backups >= 1)
  - the file is not open in any process (scan of /proc/*/fd; fuser is not installed on the pods)
usage: prune_keep3.py [--keep 3] [--dry-run] [--loop SECONDS]
"""
import argparse, glob, json, os, re, time
R = '/opt/keyframe-v12-20261106'; LOG = '/opt/t18/prune_keep3.log'
ap = argparse.ArgumentParser(); ap.add_argument('--keep', type=int, default=3); ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--loop', type=int, default=0); a = ap.parse_args()


def log(**kw):
    kw = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), dry_run=a.dry_run, **kw)
    print(json.dumps(kw), flush=True)
    with open(LOG, 'a') as f:
        f.write(json.dumps(kw) + '\n')


def open_files():
    out = set()
    for d in glob.glob('/proc/[0-9]*/fd/*'):
        try:
            out.add(os.readlink(d))
        except OSError:
            pass
    return out


def verified_backup():
    try:
        for l in open(R + '/logs/keep7b.log'):
            if '"backup_ok"' in l or re.search(r'"verified_backups": [1-9]', l):
                return True
    except OSError:
        pass
    return False


def once():
    cks = []
    for f in glob.glob(R + '/runs7b/main/step_*.pt') + glob.glob(R + '/runs7b/pre_attach_*/step_*.pt'):
        m = re.search(r'step_(\d+)\.pt$', f)
        if m and os.path.getsize(f) >= 40e9:
            cks.append((int(m.group(1)), '/runs7b/main/' in f, f))
    cks.sort(reverse=True)                       # newest step first; same step: the main copy first
    keep, drop = cks[:a.keep], cks[a.keep:]
    if not drop:
        return
    if len(keep) < a.keep:
        return log(event='held', why=f'only {len(keep)} complete checkpoints')
    if not verified_backup():
        return log(event='held', why='no verified /workspace backup in keep7b.log')
    kept = [os.path.relpath(f, R) for _, _, f in keep]
    busy = open_files()
    for st, _, f in drop:
        if f in busy:
            log(event='held', ckpt=os.path.relpath(f, R), why='open in a process'); continue
        if not a.dry_run:
            os.remove(f)
        log(event='pruned', ckpt=os.path.relpath(f, R), step=st, gb=42.4, kept=kept)
    if not a.dry_run:
        for d in glob.glob(R + '/runs7b/pre_attach_*'):
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d); log(event='removed_empty_dir', dir=os.path.relpath(d, R))


while True:
    once()
    if not a.loop:
        break
    time.sleep(a.loop)
