#!/usr/bin/env python3
"""make_bpbcheck.py (FLAGSHIP pod; 2026-12-03 05:35Z): sample for checking that the eval-side HF port computes what the trainer computes.
40 held-out docs per domain (fwedu4, nemohq, wiki, zh, code, math_web) from reels_s1/heldout_v1 (the trainer's KF_VAL_DIR) + the trainer's
val BPB per domain at step 1000 -> /opt/tmp/bpbcheck.json"""
import json, itertools
H = "/opt/fd1t/reels_s1/heldout_v1"; doms = ["fwedu4", "nemohq", "wiki", "zh", "code", "math_web"]
docs = {d: [json.loads(l) for l in itertools.islice(open(f"{H}/{d}.jsonl"), 40)] for d in doms}
v = [json.loads(l) for l in open("/opt/pretrain_next/flagship_1t_run/log.jsonl") if '"event": "val' in l]
v1000 = next(r for r in v if r["step"] == 1000)["bpb"]
json.dump(dict(docs=docs, trainer_bpb_step1000={d: v1000[d] for d in doms}), open("/opt/tmp/bpbcheck.json", "w"), ensure_ascii=False)
print("BPBCHECK_SAMPLE", {d: len(x) for d, x in docs.items()}, {d: round(v1000[d], 3) for d in doms})
