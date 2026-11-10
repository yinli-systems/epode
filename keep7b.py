#!/usr/bin/env python3
"""Checkpoint keeper for the 7B run on ONE pod (run it on each pod for that pod's own run directory).

Retention rule: never delete the only copy. Before any local checkpoint is removed: the two DiLoCo workers' outer
weights must agree (both publish theta signatures per round in the exchange dir; the newest round both have must match),
a /workspace backup must exist and read back with the same sha256, and the newest checkpoints stay. Until all of that
holds, nothing is deleted.

  milestones (step % --every == 0) are copied to <backup>/w<worker>/step_X.pt, read back, sha256-verified, then marked
  <ckpt>.bk_ok locally and <backup>/w<worker>/step_X.pt.sha256 remotely
  local deletion candidates: not among the newest --keep, and either not a milestone or a verified milestone
  only files named step_NNNNNNN.pt (+ their .outer17 / .bk_ok sidecars) directly inside --run are ever removed

usage: keep7b.py --run runs7b/main --worker 0 --backup /workspace/keyframe_v12_20261106/ckpt7b --outer-dir DIR [--every 5000 --keep 3]
"""
import argparse, glob, hashlib, json, os, re, shutil, time

PAT = re.compile(r'^step_(\d{7})\.pt$')


def log(**d):
    print(json.dumps(dict(time=time.strftime('%H:%M:%S'), **d)), flush=True)


def sha_copy(src, dst):
    h = hashlib.sha256()
    with open(src, 'rb') as f, open(dst, 'wb') as g:
        while True:
            b = f.read(64 << 20)
            if not b:
                break
            h.update(b); g.write(b)
        g.flush(); os.fsync(g.fileno())
    return h.hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(64 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def workers_agree(outer_dir, workers):
    sigs = []
    for w in range(workers):
        try:
            sigs.append(json.load(open(f'{outer_dir}/sig_w{w}.json')))
        except Exception:
            return False, 'missing sig file for worker %d' % w
    common = set(sigs[0]).intersection(*sigs[1:])
    if not common:
        return False, 'no round in common yet'
    r = max(common, key=int)
    ok = len({s[r] for s in sigs}) == 1
    return ok, f'round {r} ' + ('match' if ok else 'MISMATCH ' + str([s[r] for s in sigs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--worker', type=int, required=True); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--backup', required=True); ap.add_argument('--outer-dir', required=True)
    ap.add_argument('--every', type=int, default=5000); ap.add_argument('--keep', type=int, default=3); ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--once', action='store_true'); ap.add_argument('--solo', action='store_true', help='single worker: no peer to agree with')
    a = ap.parse_args()
    bdir = f'{a.backup}/w{a.worker}'; os.makedirs(bdir, exist_ok=True)
    while True:
        names = sorted(n for n in os.listdir(a.run) if PAT.match(n))
        step = {n: int(PAT.match(n).group(1)) for n in names}
        # 1. back up milestones (newest first never blocks: a checkpoint is complete once its final name exists)
        for n in names:
            if step[n] % a.every or os.path.exists(f'{a.run}/{n}.bk_ok'):
                continue
            src, dst = f'{a.run}/{n}', f'{bdir}/{n}'
            t0 = time.time(); s1 = sha_copy(src, dst + '.tmp'); os.replace(dst + '.tmp', dst)
            s2 = sha_file(dst)
            if s1 != s2 or os.path.getsize(dst) != os.path.getsize(src):
                log(event='backup_mismatch', ckpt=n, local=s1, remote=s2); continue
            for side in ('.outer17',):
                if os.path.exists(src + side):
                    shutil.copyfile(src + side, dst + side)
            open(dst + '.sha256', 'w').write(s1 + '\n'); open(src + '.bk_ok', 'w').write(s1 + '\n')
            log(event='backup_ok', ckpt=n, gb=round(os.path.getsize(src) / 1e9, 1), s=round(time.time() - t0), sha=s1[:16])
        # 2. prune, only when every condition of the rule holds
        verified = [n for n in names if os.path.exists(f'{a.run}/{n}.bk_ok') and os.path.exists(f'{bdir}/{n}.sha256')]
        agree, why = (True, 'solo worker') if a.solo else workers_agree(a.outer_dir, a.workers)
        newest = set(names[-a.keep:])
        cand = [n for n in names if n not in newest and (step[n] % a.every or n in verified)]
        if cand and verified and agree and len(names) - len(cand) >= 2:
            for n in cand:
                for f in (f'{a.run}/{n}', f'{a.run}/{n}.outer17', f'{a.run}/{n}.bk_ok'):
                    if os.path.exists(f):
                        os.remove(f)
                log(event='pruned', ckpt=n, kept=sorted(newest), verified_backups=len(verified), workers=why)
        elif cand:
            log(event='prune_held', candidates=len(cand), verified_backups=len(verified), workers=why)
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
