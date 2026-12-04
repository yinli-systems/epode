#!/usr/bin/env python3
"""suite_bpb.py CKPT CFG OUT_DIR TAG SUITE_DIR [SUITE_DIR ...]
Scores a flagship export on the frozen valsuite LM suites that Saga / Qwen / the Epode family were already scored on
(/opt/pretrain_next/evalsci/valsuite/{main_v2,paloma_val_v1}), with the SAME protocol as score_valsuite.py --blocks lm --max-len 2048:
  doc = <|eot|> + text, truncated to 2048 tokens (then only the bytes of the scored tokens count), BPB of a slice file =
  sum NLL / ln 2 / sum UTF-8 bytes (byte-weighted inside the slice), slice name = file name before the first dot.
Headline: if the suite manifest has 'groups' (main_v2) -> main_bpb = mean over groups of (mean of the group's slice BPBs), as main_bpb.py;
otherwise (paloma_val_v1) -> macro = equal-weight mean over slices, as the HF table ("16 sources, equal-weight mean").
Docs are batched by length with right padding (causal attention, so real tokens never see the padding); NLL only on real tokens."""
import glob, json, math, os, sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from tokenizers import Tokenizer
ck, cfg, odir, tag = sys.argv[1:5]; suites = sys.argv[5:]; MAXLEN = 2048; BUDGET = int(os.environ.get("SB_TOKENS", 12288))
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json"); m = build(ck, cfg); os.makedirs(odir, exist_ok=True)
def nbytes(s): return len(s.encode("utf-8"))
for sdir in suites:
    t0 = time.time(); name = os.path.basename(sdir.rstrip("/")); man = json.load(open(f"{sdir}/manifest.json"))
    docs = []                                                     # (slice, ids, nbytes)
    for f in sorted(glob.glob(f"{sdir}/lm/*.jsonl")):
        sl = os.path.basename(f)[:-6].split(".")[0]
        for line in open(f):
            r = json.loads(line); ids = [0] + tok.encode(r["text"], add_special_tokens=False).ids
            if len(ids) > MAXLEN: ids = ids[:MAXLEN]; nb = nbytes(tok.decode(ids[1:]))
            else: nb = nbytes(r["text"])
            docs.append((sl, ids, nb))
    order = sorted(range(len(docs)), key=lambda i: -len(docs[i][1])); acc = {}; ntrunc = sum(1 for d in docs if len(d[1]) == MAXLEN)
    i = 0
    while i < len(order):
        L = len(docs[order[i]][1]); n = max(1, BUDGET // L); batch = order[i:i + n]; i += n
        x = torch.zeros((len(batch), L), dtype=torch.long)
        for j, k in enumerate(batch): x[j, :len(docs[k][1])] = torch.tensor(docs[k][1])
        x = x.cuda()
        with torch.no_grad():
            lg = m(x).logits
        for j, k in enumerate(batch):
            n_ = len(docs[k][1]); nll = torch.nn.functional.cross_entropy(lg[j, :n_ - 1].float(), x[j, 1:n_], reduction="sum").item()
            a = acc.setdefault(docs[k][0], [0.0, 0, 0]); a[0] += nll; a[1] += docs[k][2]; a[2] += 1
        del lg
    sl_bpb = {s: round(v[0] / math.log(2) / v[1], 4) for s, v in sorted(acc.items())}
    R = dict(suite=name, ckpt=ck, tag=tag, docs=len(docs), truncated=ntrunc, seconds=round(time.time() - t0), slices=sl_bpb,
             slice_docs={s: v[2] for s, v in sorted(acc.items())})
    if man.get("groups"):
        g = {k: sum(sl_bpb[s] for s in ss) / len(ss) for k, ss in man["groups"].items()}
        R["groups"] = {k: round(v, 4) for k, v in g.items()}; R["headline"] = R["main_bpb"] = round(sum(g.values()) / len(g), 4)
    else:
        R["headline"] = R["macro"] = round(sum(sl_bpb.values()) / len(sl_bpb), 4)
    json.dump(R, open(f"{odir}/{name}_{tag}.json", "w"), indent=1)
    print("SUITEBPB", json.dumps({k: R[k] for k in ("suite", "tag", "headline", "docs", "truncated", "seconds")}), flush=True)
