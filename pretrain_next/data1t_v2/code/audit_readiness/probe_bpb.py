#!/usr/bin/env python3
"""probe_bpb.py - per-document NLL / BPB of reel samples and held-out docs under Saga-7B (same tok17 tokenizer as the reels), audit 2026-12-01.
READ-ONLY on data. Inputs: <audit>/out/samples/<chunk>.npz (random docs saved by verify_reels_fast.py, leading EOT included) and
/opt/fd1t/reels_s1/heldout/<group>.jsonl (JSON strings). Each doc: EOT + first <=2047 doc tokens; the model predicts the doc tokens given the
leading EOT (Saga's BOS). BPB = sum NLL (nats) / ln 2 / UTF-8 bytes of the decoded scored tokens (special tokens decoded as their literal text).
Right-padded batches, no attention mask needed (causal; MoE routing is per token with no capacity drop).
One GPU (CUDA_VISIBLE_DEVICES), allocator capped at --mem-gb. Output: <audit>/out/bpb_docs.jsonl (one line per doc, resumable).
  probe_bpb.py --n 300 --maxlen 2048 [--mem-gb 36] [--tok-budget 16384]"""
import argparse, glob, json, math, os, random, sys, time
# the pod's default HF_HOME is /workspace (geesefs, jams): force every HF cache into the audit dir and never use trust_remote_code
for _k in ("HF_HOME", "HF_MODULES_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
    os.environ[_k] = "/opt/fd1t_audit_20261201/cache/" + _k.lower()
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/opt/saga_math/init/Saga-7B-Instruct_mix07"); ap.add_argument("--audit", default="/opt/fd1t_audit_20261201")
ap.add_argument("--heldout", default="/opt/fd1t/reels_s1/heldout"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--maxlen", type=int, default=2048)
ap.add_argument("--mem-gb", type=float, default=36); ap.add_argument("--tok-budget", type=int, default=16384); ap.add_argument("--only", default="")
A = ap.parse_args(); EOT = 0
torch.cuda.set_per_process_memory_fraction(min(1.0, A.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
from tokenizers import Tokenizer
tk = Tokenizer.from_file(f"{A.model}/tokenizer.json")
# ---- docs to score
jobs = []   # (set, name, idx, ids)
for f in sorted(glob.glob(f"{A.audit}/out/samples/*.npz")):
    name = os.path.basename(f)[:-4]; z = np.load(f); off = z["off"]; idx = z["idx"]; dl = z["doclen"]
    order = list(range(len(idx))); random.Random(7).shuffle(order)
    for j in order[:A.n]:
        ids = z["tok"][off[j]:off[j + 1]][:A.maxlen].astype(np.int64)
        if len(ids) >= 2: jobs.append(("reel", name, int(idx[j]), ids, int(dl[j])))
for f in sorted(glob.glob(f"{A.heldout}/*.jsonl")):
    name = "heldout_" + os.path.basename(f)[:-6]
    if os.path.getsize(f) == 0: continue
    lines = open(f).read().splitlines(); pick = random.Random(11).sample(range(len(lines)), min(A.n, len(lines)))
    for i in pick:
        t = json.loads(lines[i]); t = t if isinstance(t, str) else (t.get("text") or "")
        full = tk.encode(t, add_special_tokens=False).ids; ids = np.asarray([EOT] + full[:A.maxlen - 1], np.int64)
        if len(ids) >= 2: jobs.append(("heldout", name, i, ids, len(full)))
if A.only: jobs = [j for j in jobs if j[1] in A.only.split(",")]
outf = f"{A.audit}/out/bpb_docs.jsonl"; done = set()
if os.path.exists(outf):
    for l in open(outf):
        r = json.loads(l); done.add((r["name"], r["idx"]))
jobs = [j for j in jobs if (j[1], j[2]) not in done]
print(time.strftime("%H:%M:%S"), "docs to score", len(jobs), "already", len(done), flush=True)
# ---- model (as posttrain_small/ev2/loglik.py: repo modeling file, fp32 load, >=2-D non-router weights -> bf16)
import importlib.util, types
pkg = "epode_audit"; m = types.ModuleType(pkg); m.__path__ = [A.model]; sys.modules[pkg] = m   # modeling file imported in place (no module cache)
spec = importlib.util.spec_from_file_location(pkg + ".modeling_epode", f"{A.model}/modeling_epode.py"); rt = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rt; spec.loader.exec_module(rt)
cfg = rt.EpodeConfig.from_pretrained(A.model, local_files_only=True)
model, info = rt.EpodeForCausalLM.from_pretrained(A.model, config=cfg, local_files_only=True, torch_dtype=torch.float32, output_loading_info=True)
assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), info
for n_, p in model.named_parameters():
    if p.ndim >= 2 and not n_.endswith("ffn.router") and p.is_floating_point(): p.data = p.data.to(torch.bfloat16)
model = model.cuda().eval()
print(time.strftime("%H:%M:%S"), "model loaded; GPU mem GB", round(torch.cuda.memory_allocated() / 2**30, 1), flush=True)
jobs.sort(key=lambda j: len(j[3]))
fo = open(outf, "a"); t0 = time.time(); ntok = 0; i = 0; nbat = 0
with torch.inference_mode():
    while i < len(jobs):
        k = i + 1
        while k < len(jobs) and (k + 1 - i) * len(jobs[k][3]) <= A.tok_budget: k += 1   # sorted ascending: the last doc is the longest
        batch = jobs[i:k]; T = max(len(j[3]) for j in batch); nbat += 1
        x = torch.zeros(len(batch), T, dtype=torch.long)
        for b, j in enumerate(batch): x[b, :len(j[3])] = torch.from_numpy(j[3])
        x = x.cuda(); logits = model(input_ids=x).logits
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none").view(len(batch), T - 1)
        nll = nll.float().cpu().numpy(); del logits
        for b, j in enumerate(batch):
            L = len(j[3]); s = float(nll[b, :L - 1].sum()); txt = tk.decode(j[3][1:].tolist(), skip_special_tokens=False); nb = len(txt.encode("utf-8"))
            fo.write(json.dumps(dict(set=j[0], name=j[1], idx=j[2], doclen=j[4], ntok=L - 1, nbytes=nb, nll=round(s, 4),
                                     nll_tok=round(s / (L - 1), 5), bpb=round(s / math.log(2) / max(nb, 1), 5))) + "\n")
            ntok += L - 1
        fo.flush(); i += len(batch)
        if nbat % 25 == 0: print(time.strftime("%H:%M:%S"), i, len(jobs), f"{ntok / (time.time() - t0):.0f} tok/s", flush=True)
print(time.strftime("%H:%M:%S"), "PROBE_DONE", i, f"{ntok / (time.time() - t0):.0f} tok/s", flush=True)
