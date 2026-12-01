#!/usr/bin/env python3
"""compact_reels_chunk.py - write a CLEAN COPY of a reels chunk with listed documents removed (fix_blockers 2026-12-01, tasks 1c/4).
NEVER modifies the source chunk. Output goes to --out-root/<chunk>/ (default /opt/fd1t/fix_blockers/reels_clean, i.e. outside reels_s1, so
make_mix / reels_loop5 / verify scripts never pick it up by accident). Swapping it into reels_s1 is a separate,step.

Why compaction (not in-place masking): the trainer (kf12_reels.Domain.read via fast_reels.SkipMixedReels) reads fixed seq+1 windows at
aligned offsets and computes loss on EVERY position (keyframe_train_take5_v4 ce_chunk: cross_entropy(reduction="sum"), no ignore index).
 - overwriting a doc with EOT padding keeps the size but trains EOT->EOT (about 0.3% of zh tokens) and would NOT reach the /workspace
   backup (sync_ws2 uses rsync --size-only, an equal-size overwrite is never copied);
 - overwriting with other text duplicates data / cuts documents mid-text (teaches stopping in the middle).
Removing whole documents keeps every invariant: documents stay EOT-led and never split across parts (each part is compacted on its own),
training has not started so no reader positions exist yet. Cost: one part (~2 GB) of transient disk per worker when swapping in place.

Drop lists (any combination; each line/entry = part, start = offset of the doc's leading EOT inside the part, len incl. EOT):
  --decon  DIR : decon_v2_scan_reels.py output (<DIR>/<chunk>/part-NNNN.decon.npz)
  --extra  JSONL : further {"part": "part-NNNN", "start": S, "len": L, ...} lines (e.g. confirmed junk from junk_refine.py)
Every listed span is checked: it must start with EOT and end right before the next EOT (or the part end), else the run aborts.
Writes <out>/<chunk>/part-NNNN.u16 (+ .removed.npz sidecar: starts/lengths of removed docs in the ORIGINAL part, for audit/reversal from the
original) and CHUNK.json (= original + stats.kept/tokens updated + "compaction" record).
  compact_reels_chunk.py --chunk chat_c000 --decon /opt/fd1t/fix_blockers/decon_v2 [--extra junk.jsonl] [--out-root DIR] [--dry]
"""
import argparse, collections, glob, json, os, shutil, sys, time
import numpy as np
R = os.environ.get("FD1T_REELS_ROOT", "/opt/fd1t/reels_s1"); EOT = 0   # env override only for tests on copies


def load_spans(chunk, decon_dir, extra):
    sp = collections.defaultdict(dict); why = collections.Counter()
    if decon_dir:
        for f in sorted(glob.glob(f"{decon_dir}/{chunk}/part-*.decon.npz")):
            pn = os.path.basename(f).split(".")[0]; z = np.load(f)
            for s, l in zip(z["start"].tolist(), z["length"].tolist()): sp[pn][s] = l; why["decon_v2"] += 1
    for f in (extra or []):
        for line in open(f):
            if not line.strip(): continue
            x = json.loads(line)
            if x.get("chunk", chunk) != chunk: continue
            if x.get("keep"): continue
            if x["start"] in sp[x["part"]]: continue
            sp[x["part"]][x["start"]] = x["len"]; why[x.get("kind", "extra")] += 1
    return sp, why


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--chunk", required=True); ap.add_argument("--decon", default=""); ap.add_argument("--extra", action="append")
    ap.add_argument("--out-root", default="/opt/fd1t/fix_blockers/reels_clean"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--min-free-gb", type=float, default=150)
    ap.add_argument("--out-name", default="", help="output chunk dir name (default = --chunk), e.g. synth_v_c000_cap")
    ap.add_argument("--inplace-approved", default="", help="OPTION A, ONLY after an explicit OK: the approval note (who/when). Replaces each part of "
                    "reels_s1/<chunk> atomically (part-NNNN.u16.tmp -> os.replace); removed docs' TOKENS + offsets go to --sidecar-root so restore_reels_chunk.py "
                    "can rebuild the original byte-for-byte; the original CHUNK.json is kept as CHUNK.pre_compaction.json")
    ap.add_argument("--sidecar-root", default="")
    a = ap.parse_args(); src = f"{R}/{a.chunk}"; inplace = bool(a.inplace_approved)
    dst = src if inplace else f"{a.out_root}/{a.out_name or a.chunk}"; side = (f"{a.sidecar_root}/{a.chunk}" if a.sidecar_root else f"{src}/_removed_v2") if inplace else dst   # default: inside the chunk dir (backed up by sync_ws2; the trainer globs only <chunk>/*.u16)
    if not inplace:
        assert os.path.abspath(dst) != os.path.abspath(src) and not os.path.abspath(dst).startswith(os.path.abspath(R) + "/"), "never write inside reels_s1"
    else:
        assert not glob.glob(f"{src}/CHUNK.pre_compaction.json"), "chunk already compacted once: restore first or use a new list on the compacted data"
        import subprocess
        others = [l for l in subprocess.run(["ps", "-eo", "cmd"], capture_output=True, text=True).stdout.splitlines() if "compact_reels_chunk" not in l]
        assert not any(f"--chunk {a.chunk}" in l + " " or f"/{a.chunk}/" in l for l in others), "another process uses this chunk"
    meta = json.load(open(f"{src}/CHUNK.json")); parts = sorted(glob.glob(f"{src}/part-*.u16"))
    if a.decon:   # the decon list must cover every part, else we would silently keep contaminated parts
        have = {os.path.basename(f).split(".")[0] for f in glob.glob(f"{a.decon}/{a.chunk}/part-*.decon.npz")}
        miss = [os.path.basename(p)[:-4] for p in parts if os.path.basename(p)[:-4] not in have]
        assert not miss, f"decon scan missing for parts {miss}"
    sp, why = load_spans(a.chunk, a.decon, a.extra)
    need = (max(os.path.getsize(p) for p in parts) if inplace else sum(os.path.getsize(p) for p in parts)) / 2**30; st = os.statvfs("/opt")
    free = st.f_bavail * st.f_frsize / 2**30
    print(f"{a.chunk}: parts {len(parts)}, docs listed {sum(len(v) for v in sp.values())} {dict(why)}, needs <= {need:.1f} GB, free {free:.0f} GB", flush=True)
    if a.dry: return
    assert free - need >= a.min_free_gb, f"disk floor: free {free:.0f} GB - {need:.1f} GB < {a.min_free_gb} GB"
    os.makedirs(dst, exist_ok=True); os.makedirs(side, exist_ok=True); tot = collections.Counter()
    if inplace: shutil.copy2(f"{src}/CHUNK.json", f"{src}/CHUNK.pre_compaction.json")
    for p in parts:
        pn = os.path.basename(p)[:-4]; x = np.memmap(p, np.uint16, "r"); e = np.flatnonzero(x == EOT); bnd = np.r_[e, len(x)]
        assert len(e) and e[0] == 0, f"{pn}: part does not start with EOT"
        drop = sp.get(pn, {}); starts = np.array(sorted(drop), np.int64)
        idx = np.searchsorted(e, starts)
        assert (idx < len(e)).all() and (e[idx] == starts).all(), f"{pn}: a listed start is not a document start"
        lens = np.array([drop[s] for s in starts.tolist()], np.int64)
        assert (bnd[idx + 1] - starts == lens).all(), f"{pn}: a listed length does not match the document"
        keep = np.ones(len(e), bool); keep[idx] = False
        # keep spans = runs of consecutive kept docs -> copy contiguous slices (no per-doc python loop)
        k = np.r_[False, keep, False].astype(np.int8); d = np.diff(k); rs = np.flatnonzero(d == 1); re_ = np.flatnonzero(d == -1)
        out = f"{dst}/{pn}.u16"; n_old = len(x)
        if not len(starts) and inplace: tot["docs_in"] += len(e); tot["tokens_in"] += n_old; continue
        rem = (np.concatenate([np.asarray(x[s0:s0 + l0]) for s0, l0 in zip(starts.tolist(), lens.tolist())]) if len(starts) and inplace
               else np.zeros(0, np.uint16))   # copy mode: the source chunk stays, offsets are enough
        np.savez(f"{side}/{pn}.removed.npz", start=starts, length=lens, tokens=rem, n_old=n_old)   # sidecar FIRST (reversibility)
        with open(out + ".tmp", "wb") as w:
            for i0, i1 in zip(rs, re_): w.write(np.ascontiguousarray(x[bnd[i0]:bnd[i1]]).tobytes())
        del x
        os.replace(out + ".tmp", out)
        n_new = os.path.getsize(out) // 2; len_x = n_old
        assert n_new == len_x - int(lens.sum())
        tot["docs_in"] += len(e); tot["docs_removed"] += len(starts); tot["tokens_in"] += len_x; tot["tokens_removed"] += int(lens.sum())
        print(time.strftime("%H:%M:%S"), pn, "removed", len(starts), "docs", int(lens.sum()), "tokens", flush=True)
    m2 = json.loads(json.dumps(meta)); s = m2["stats"]; m2["chunk"] = a.out_name or a.chunk
    s["kept"] = int(s["kept"]) - tot["docs_removed"]; s["tokens"] = int(s["tokens"]) - tot["tokens_removed"]
    assert s["kept"] == tot["docs_in"] - tot["docs_removed"], (s["kept"], tot)
    m2["compaction"] = dict(source=src, mode="inplace" if inplace else "copy", approval=a.inplace_approved or None, sidecars=side, created_utc=time.strftime("%FT%TZ", time.gmtime()), removed_by_reason=dict(why), **tot,
                            decon_index="/opt/fd1t/decon/master_index13.npz (v2, 120 sets)" if a.decon else None, extra_lists=a.extra or [])
    json.dump(m2, open(f"{dst}/CHUNK.json.tmp", "w"), indent=1); os.replace(f"{dst}/CHUNK.json.tmp", f"{dst}/CHUNK.json")
    print("COMPACT_DONE", a.chunk, json.dumps(dict(tot)))


if __name__ == "__main__":
    main()
