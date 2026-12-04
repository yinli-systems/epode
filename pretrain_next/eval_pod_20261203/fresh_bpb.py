#!/usr/bin/env python3
"""fresh_bpb.py CKPT CFG FRESH_DIR OUT_JSON.
Bits per byte on the frozen FRESH set (fresh_bpb_v1, built by fresh_bpb_20261204/fetch_fresh.py + freeze_fresh.py): documents created after
every training-data cutoff (new Wikipedia articles en/zh, new Math StackExchange Q&A, new arXiv math abstracts, new GitHub code), so it
measures generalisation rather than fit to the training sources, and it compares any models on equal terms (BPB does not depend on the
tokenizer; Saga x24q runs with its own config). Same scoring as bpb_check.py: doc = <|eot|> + text, first 4096 tokens, sum NLL / ln 2 /
UTF-8 bytes of the scored text. Reports per domain, per code language, a macro mean over domains and a byte-weighted mean."""
import collections, glob, json, math, os, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, cfg, fdir, out = sys.argv[1:5]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, cfg)
acc = collections.defaultdict(lambda: [0.0, 0]); t0 = time.time(); ndoc = 0
for p in sorted(glob.glob(f"{fdir}/*.jsonl")):
    for line in open(p):
        r = json.loads(line); ids = [0] + tok.encode(r["text"], add_special_tokens=False).ids[:4095]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            lg = m(x).logits.float()
        nll = torch.nn.functional.cross_entropy(lg[0, :-1], x[0, 1:], reduction="sum").item()
        nb = len(tok.decode(ids[1:]).encode("utf-8")); ndoc += 1
        for k in [r["domain"]] + ([f"code_{r['lang']}"] if r.get("lang") else []):
            acc[k][0] += nll; acc[k][1] += nb
dom = {k: round(v[0] / math.log(2) / v[1], 4) for k, v in acc.items()}
main = [k for k in dom if not k.startswith("code_") or k == "code_new"]
R = dict(ckpt=ck, cfg=cfg, fresh_dir=fdir, docs=ndoc, seconds=round(time.time() - t0), bpb=dom,
         macro=round(sum(dom[k] for k in main) / len(main), 4),
         byte_weighted=round(sum(acc[k][0] for k in main) / math.log(2) / sum(acc[k][1] for k in main), 4))
json.dump(R, open(out, "w"), indent=1); print("FRESHBPB", json.dumps({k: R[k] for k in ("macro", "byte_weighted", "bpb", "docs", "seconds")}), flush=True)
