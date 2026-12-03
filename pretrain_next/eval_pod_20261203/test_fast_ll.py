#!/usr/bin/env python3
"""test_fast_ll.py CKPT OUT_JSON [stockvar] (EVAL pod, one GPU; 2026-12-03 11:25Z): FastHFLM must give lm-eval's numbers. Runs the same
limited task set through stock HFLM and FastHFLM on one loaded model (log_samples) and compares every request's loglikelihood and
greedy flag, every doc's prediction, and each task's metric; prints the wall time of both.
Tasks: mmlu_continuation 5-shot (8 docs per subject), mmlu 5-shot letters (4 per subject), cmmlu 0-shot (4 per subject),
hellaswag 0-shot (200), arc_challenge 0-shot (200)."""
import json, sys, time, torch
MODE = sys.argv[3] if len(sys.argv) > 3 else 'fast'; sys.argv = sys.argv[:3]
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from fast_ll import FastHFLM
from transformers import PreTrainedTokenizerFast
import lm_eval
from lm_eval.models.huggingface import HFLM
ck, out = sys.argv[1], sys.argv[2]
tok = PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
model = build(ck, "/opt/flag_eval/full_C.json")
SETS = [(["mmlu_continuation"], 5, 8), (["mmlu"], 5, 4), (["cmmlu"], 0, 4), (["hellaswag"], 0, 200), (["arc_challenge"], 0, 200)]
if MODE == "stockvar": SETS = SETS[:2] + SETS[3:4]
R = {}
# MODE fast: stock HFLM (auto, max 64) vs FastHFLM. MODE stockvar (calibration, 12-03 11:10Z): stock HFLM auto (max 64) vs stock HFLM
# batch 8, i.e. how much lm-eval itself moves when only the batch composition changes (MoE routing + bf16 kernels).
class HFLM8(HFLM): pass
# (batch 8 fixed ran out of memory on the longest 5-shot cloze requests; the calibration variant is auto capped at 16)
VARIANTS = [(HFLM, "auto", 64), (FastHFLM, "auto", 64)] if MODE == "fast" else [(HFLM, "auto", 64), (HFLM8, "auto", 16)]
for cls, bsz, mbs in VARIANTS:
    lm = cls(pretrained=model, tokenizer=tok, batch_size=bsz, max_batch_size=mbs, max_length=4096, add_bos_token=True)
    for tasks, nfs, lim in SETS:
        t0 = time.time(); torch.manual_seed(0)
        r = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=nfs, limit=lim, bootstrap_iters=0, log_samples=True)
        R[(cls.__name__, tasks[0])] = dict(sec=time.time() - t0, results=r["results"], samples=r["samples"])
        print("RUN", cls.__name__, tasks[0], round(time.time() - t0), "s", flush=True)
rep = {}
for tasks, nfs, lim in SETS:
    a, b = R[(VARIANTS[0][0].__name__, tasks[0])], R[(VARIANTS[1][0].__name__, tasks[0])]
    dmax, nreq, gflip, pflip, ndoc = 0.0, 0, 0, 0, 0
    for t in a["samples"]:
        da = {s["doc_id"]: s for s in a["samples"][t]}; db = {s["doc_id"]: s for s in b["samples"][t]}
        for k, sa in da.items():
            sb = db[k]; ndoc += 1
            la = [x[0] for x in sa["resps"]]; lb = [x[0] for x in sb["resps"]]
            for (x, y) in zip(la, lb):
                x0, x1 = x; y0, y1 = y; nreq += 1; dmax = max(dmax, abs(float(x0) - float(y0))); gflip += (bool(x1) != bool(y1))
            pa = max(range(len(la)), key=lambda q: float(la[q][0])); pb = max(range(len(lb)), key=lambda q: float(lb[q][0])); pflip += pa != pb
    met = {t: {k: (round(a["results"][t][k] * 100, 2), round(b["results"][t][k] * 100, 2)) for k in a["results"][t] if isinstance(a["results"][t][k], float) and "stderr" not in k}
           for t in a["results"] if t == tasks[0]}
    rep[tasks[0]] = dict(docs=ndoc, requests=nreq, max_abs_loglik_diff=round(dmax, 4), greedy_flips=gflip, argmax_pred_flips=pflip,
                         stock_s=round(a["sec"]), fast_s=round(b["sec"]), speedup=round(a["sec"] / max(1e-9, b["sec"]), 2), metric_stock_vs_fast=met)
    print("CMP", tasks[0], json.dumps(rep[tasks[0]]), flush=True)
json.dump(rep, open(out, "w"), indent=1); print("TEST_FAST_LL_DONE", flush=True)
