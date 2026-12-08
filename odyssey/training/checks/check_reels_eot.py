#!/usr/bin/env python3
"""Check 1 - every document is closed by EOT (CPU, read-only).

Reel layout (build_reels_next.py / build_chat_reel.py / long_docs_reel.py): each part file is
    EOT doc EOT doc ... EOT doc EOT
so every document is followed by EOT and the model always gets the target "EOT after the last token". The v12 builder
wrote EOT only before each document, so the last document of every part had no closing EOT.
Fails when a part does not start AND end with EOT, or when it holds empty documents (EOT EOT inside the part).

usage: check_reels_eot.py DOMAIN_DIR [DOMAIN_DIR ...]       (or --root ROOT --mix "a=0.1,b=0.2")
exit 0 = all pass
"""
import argparse, glob, json, sys
import numpy as np

EOT = 0


def check_domain(d, dtype=np.uint16):
    files = sorted(glob.glob(f'{d}/*.u16')) or sorted(glob.glob(f'{d}/*.u32'))
    if not files:
        return dict(domain=d, ok=False, why='no part files')
    bad, docs, empty, tokens = [], 0, 0, 0
    for f in files:
        a = np.memmap(f, dtype=np.uint32 if f.endswith('.u32') else dtype, mode='r')
        tokens += len(a)
        if len(a) < 2 or a[0] != EOT or a[-1] != EOT:
            bad.append(f'{f}: first={int(a[0]) if len(a) else None} last={int(a[-1]) if len(a) else None}')
            continue
        e = np.flatnonzero(a == EOT)
        docs += len(e) - 1
        empty += int((np.diff(e) == 1).sum())
    ok = not bad and empty == 0
    why = (f'{len(bad)} of {len(files)} parts not EOT-led and EOT-closed (rebuild with build_reels_next.py): {bad[:2]}' if bad
           else f'{empty} empty documents' if empty else '')
    return dict(domain=d, ok=ok, parts=len(files), docs=docs, tokens=tokens, empty_docs=empty, why=why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('domains', nargs='*'); ap.add_argument('--root', default=''); ap.add_argument('--mix', default='')
    a = ap.parse_args()
    ds = list(a.domains) + [f'{a.root}/{x.split("=")[0]}' for x in a.mix.split(',') if x]
    rows = [check_domain(d) for d in ds]
    for r in rows:
        print(('PASS ' if r['ok'] else 'FAIL ') + json.dumps(r, ensure_ascii=False))
    print('CHECK_REELS_EOT', 'OK' if all(r['ok'] for r in rows) else 'FAIL', len(rows))
    sys.exit(0 if rows and all(r['ok'] for r in rows) else 1)


if __name__ == '__main__':
    main()
