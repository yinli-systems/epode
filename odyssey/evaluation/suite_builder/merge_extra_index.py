#!/usr/bin/env python3
"""merge_extra_index.py - add the eval sets that master_index13 does not cover to the training decon index ( 2026-11-30).
1. write one item per line for each uncovered set to /opt/evalsuite/decon_extra/<task>.txt (question + choices / answers; reading
   passages of Wikipedia-sourced sets (cmrc2018) and NLI premises are left out: they are ordinary encyclopedia/news sentences)
2. decontam.py build --extra-dir /opt/evalsuite/decon_extra --out /opt/evalsuite/extra_index13.npz (generic 13-grams in >=25 items dropped)
3. merged = master_index13 + extra (union of grams, extra bench ids offset) -> /opt/fd1t/decon/master_index13_v2.npz (+ .meta.json)
The caller swaps it in place of master_index13.npz (backup kept); scans started afterwards use it."""
import json, os, subprocess, sys
import numpy as np
FULL = "/opt/evalsuite/full"; OUTD = "/opt/evalsuite/decon_extra"
SETS = {"copa": "q+c", "logiqa": "ctx+q+c", "mmlu_cf": "q+c", "mathqa": "q+c", "svamp": "p", "amc23": "p", "rte": "hyp", "anli": "hyp",
        "wic": "q", "chinese_simpleqa": "p+a", "cmrc2018": "question", "ocnli": "q", "afqmc": "q", "agieval": "q+c", "gsm1k": "p", "global_mmlu": "q+c"}


def text(r, mode):
    if r["type"] == "mc":
        q = r["question"]
        if mode == "hyp":                      # NLI: keep only the hypothesis line of our prompt
            q = q.split("\n")[1] if "\n" in q else q
        s = (r["context"] + " " if mode.startswith("ctx") else "") + q
        if "+c" in mode: s += " " + " ".join(r["choices"])
        return s
    p = r["prompt"]
    if mode == "question":
        return p.split("问题：", 1)[-1].split("\n")[0]
    return p + (" " + " ".join(r.get("answers", [])) if "+a" in mode else "")


def main():
    os.makedirs(OUTD, exist_ok=True); counts = {}
    for t, mode in SETS.items():
        p = f"{FULL}/{t}.jsonl"
        if not os.path.exists(p): counts[t] = "missing"; continue
        n = 0
        with open(f"{OUTD}/{t}.txt", "w") as fo:
            for l in open(p):
                s = " ".join(text(json.loads(l), mode).split())
                if len(s) >= 40: fo.write(s + "\n"); n += 1
        counts[t] = n
    print("ITEMS", counts, flush=True)
    py = "/opt/fd1t/venv/bin/python"; dc = "/opt/fd1t/code/pipeline/decontam.py"
    subprocess.run([py, dc, "build", "--out", "/opt/evalsuite/extra_index13.npz", "--extra-dir", OUTD], check=True)
    a = np.load("/opt/fd1t/decon/master_index13_v1_104sets.npz")   # always merge onto the original 104-set index
    b = np.load("/opt/evalsuite/extra_index13.npz")
    names = list(a["names"]) + ["x_" + n for n in b["names"]]
    G = np.concatenate([a["grams"], b["grams"]]); B = np.concatenate([a["bench"].astype(np.uint16), (b["bench"].astype(np.uint32) + len(a["names"])).astype(np.uint16)])
    o = np.argsort(G, kind="stable"); G, B = G[o], B[o]; keep = np.r_[True, G[1:] != G[:-1]]
    np.savez("/opt/fd1t/decon/master_index13_v2.npz", grams=G[keep], bench=B[keep], names=np.array(names))
    meta = dict(base="master_index13_v1_104sets.npz", base_grams=int(len(a["grams"])), extra_grams=int(len(b["grams"])), merged_grams=int(keep.sum()),
                extra_sets=counts, names=len(names))
    json.dump(meta, open("/opt/fd1t/decon/master_index13_v2.meta.json", "w"), indent=1); print("MERGED", meta)


if __name__ == "__main__":
    main()
