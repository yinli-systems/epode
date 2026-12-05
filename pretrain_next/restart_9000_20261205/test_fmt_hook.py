#!/usr/bin/env python3
"""test_fmt_hook.py (flagship pod, CPU only, nice 19; 2026-12-05): checks the format-data hook of train_extreme_entry_rbias_fmt.py on
the REAL reader classes (kf12_reels / fast_reels with the entry's unpinned next) and the real reels + MIX, without touching the GPU or the
running training: (a) the share of replaced rows ~ 1/FMT_EVERY, (b) two readers built the same way give identical rows (both ranks),
(c) a reader that skips the first batches (foreign micros) and then reads gives the same rows as one that read them (rank lockstep),
(d) replaced rows equal the expected format rows, the others equal the unhooked stream."""
import json, os, re, sys, types, hashlib
sys.path[:0] = ["/opt/keyframe-v12-20261106", "/opt/pretrain_next/epic15a19_20261129/code"]
import numpy as np, torch
src = open("/opt/flag_setup/restart_9000/entry/train_extreme_entry_rbias_fmt.py").read()
fmt_part = src[src.index("# ---- 2 format data"):src.index("# ---- 1 router fix")]
import kf12_reels
def _next_unpinned(self, batch):                      # same as the production entry's EXTREME_LAZY_PIN version
    out = np.empty((batch, self.row), dtype=np.int64)
    picks = self.rng.choice(len(self.domains), size=batch, p=self.p)
    for i, pick in enumerate(picks):
        domain = self.domains[pick]; epoch, offset = divmod(self.position[domain.name], domain.rows)
        out[i] = domain.read(int(self.order(domain, epoch)[offset])); self.position[domain.name] += 1
    return torch.from_numpy(out)
kf12_reels.MixedReels.next = _next_unpinned
import fast_reels
plain = type("PlainReels", (fast_reels.SkipMixedReels,), {})            # unhooked reference subclass
ns = dict(os=os, sys=sys, json=json)
os.environ["FMT_ROWS"] = "/opt/fd1t/fmt_v4_1/rows.u16"; os.environ["FMT_EVERY"] = os.environ.get("TEST_EVERY", "250")
exec(fmt_part, ns)
ns["_install_fmt"](fast_reels)
MIX = open("/opt/flag_setup/restart_9000/orig_cmdline_torchrun_2216.txt").read().split("\n"); MIX = MIX[MIX.index("--mix") + 1]
mk = lambda cls: cls("/opt/fd1t/reels_s1", MIX, 4096, 20261130)
a, b, c, ref = mk(fast_reels.SkipMixedReels), mk(fast_reels.SkipMixedReels), mk(fast_reels.SkipMixedReels), mk(plain)
rows = np.memmap("/opt/fd1t/fmt_v4_1/rows.u16", dtype=np.uint16, mode="r").reshape(-1, 4097)
B = 14; nb = int(os.environ.get("TEST_BATCHES", "60")); rep = same_ab = same_c = ok_rows = tot = 0
for i in range(nb):
    base = sum(a.position.values())
    xa, xb, xr = a.next(B), b.next(B), ref.next(B)
    if i < nb // 2: c.skip(B)
    else: xc = c.next(B); same_c += int(torch.equal(xa, xc))
    same_ab += int(torch.equal(xa, xb))
    for j in range(B):
        g = base + j; tot += 1
        hit = int(hashlib.sha256(str(g).encode()).hexdigest()[:8], 16) % int(os.environ["FMT_EVERY"]) == 0
        if hit:
            rep += 1; k = int(hashlib.sha256(("fmt" + str(g)).encode()).hexdigest()[:12], 16) % len(rows)
            ok_rows += int(np.array_equal(xa[j].numpy(), rows[k].astype(np.int64)))
        else:
            ok_rows += int(torch.equal(xa[j], xr[j]))
print("FMTTEST", json.dumps(dict(rows=tot, replaced=rep, share=round(rep / tot, 4), every=int(os.environ["FMT_EVERY"]), batches_equal_ab=f"{same_ab}/{nb}",
                                 skip_then_read_equal=f"{same_c}/{nb - nb // 2}", rows_as_expected=f"{ok_rows}/{tot}")))
