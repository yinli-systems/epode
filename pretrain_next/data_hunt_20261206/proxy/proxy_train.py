#!/usr/bin/env python3
"""proxy_train.py ARM OUT_DIR.
SYNTH proxy A/B: the flagship (15B MoE) cannot train on an A40, so two small dense models (~90M, our tok17 vocabulary) are trained from
scratch on the SAME token budget and the SAME base rows:
  A      = sample of the live flagship s1 mix (proxy_s1/train_base.u16, slices of every --mix chunk by weight)
  SYNTH  = the same row order, but every row with hash(i) % 100 < FRAC is replaced by a SYNTH row (K4 rows, query + answer, decontaminated)
Then: validation bits/byte on held-out s1 slices per group (proxy_s1/val/*.u16), on FineWiki / OpenStax / peS2o sample text (knowledge
prose the model never trained on), and lm-eval 0-shot ARC-e/ARC-c/SciQ/PIQA/HellaSwag/WinoGrande/BoolQ/OBQA (acc_norm where present).
Env: TOK (tokens, default 400M), FRAC (percent, default 25), SEED. Writes OUT_DIR/{train.log, result.json, hf/}."""
import glob, hashlib, json, math, os, sys, time
import numpy as np, torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
ARM, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
P = "/opt/flag_eval/data_hunt"; S1 = f"{P}/proxy_s1"; SYN = os.environ.get("SYN_ROWS", f"{P}/K4b/rows.u16")
TOK = int(os.environ.get("TOK", "300000000")); FRAC = int(os.environ.get("FRAC", "25")) if ARM != "A" else 0
SEQ = 1024; MB = int(os.environ.get("MB", "32")); ACC = 96 // MB; ROWS_STEP = MB * ACC; STEPS = TOK // (ROWS_STEP * SEQ); LR = 1.5e-3; WARM = 200
torch.manual_seed(1206); dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
logf = open(f"{O}/train.log", "a")
def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); logf.write(s + "\n"); logf.flush()
H = lambda *a: int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:12], 16)
base = np.memmap(f"{S1}/train_base.u16", dtype=np.uint16, mode="r"); nb = (len(base) - 1) // SEQ
syn = np.fromfile(SYN, dtype=np.uint16) if FRAC else None
ns = (len(syn) - 1) // SEQ if FRAC else 0
need = STEPS * ROWS_STEP
assert nb >= need, f"base rows {nb} < needed {need}"
order = np.random.RandomState(7).permutation(nb)[:need]                     # same base rows, same order, both arms
use_syn = np.array([H("syn", i) % 100 < FRAC for i in range(need)]) if FRAC else np.zeros(need, bool)
syn_order = np.random.RandomState(8).permutation(ns) if FRAC else None
log(f"ARM {ARM} FRAC {FRAC}% steps {STEPS} rows/step {ROWS_STEP} tokens {STEPS * ROWS_STEP * SEQ / 1e6:.0f}M base_rows {nb} syn_rows {ns} "
    f"syn_used {int(use_syn.sum())} ({use_syn.sum() * SEQ / 1e6:.0f}M tok)")
assert not FRAC or use_syn.sum() <= ns, "not enough SYNTH rows (no repeats allowed)"
syn_ptr = np.cumsum(use_syn) - 1
def row(i):
    if use_syn[i]:
        j = syn_order[syn_ptr[i]]; return syn[j * SEQ: j * SEQ + SEQ + 1]
    j = order[i]; return base[j * SEQ: j * SEQ + SEQ + 1]
cfg = LlamaConfig(vocab_size=65536, hidden_size=640, intermediate_size=1728, num_hidden_layers=10, num_attention_heads=10, num_key_value_heads=10,
                  max_position_embeddings=2048, rope_theta=10000.0, tie_word_embeddings=True, bos_token_id=0, eos_token_id=0, pad_token_id=0)
m = LlamaForCausalLM(cfg).to(dev); m.config._attn_implementation = "sdpa"
log("params", sum(p.numel() for p in m.parameters()) / 1e6, "M")
def _fwd_loss(x):   # 12-06 04:10: compiled forward + loss (was 48.7k tok/s eager)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = m(input_ids=x[:, :-1]).logits
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, 65536), x[:, 1:].reshape(-1))
fwd_loss = torch.compile(_fwd_loss) if os.environ.get("COMPILE", "1") == "1" else _fwd_loss
dec = [p for n, p in m.named_parameters() if p.dim() >= 2]; nodec = [p for n, p in m.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([dict(params=dec, weight_decay=0.1), dict(params=nodec, weight_decay=0.0)], lr=LR, betas=(0.9, 0.95), eps=1e-8, fused=True)
sched = lambda s: LR * min(1, (s + 1) / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / STEPS))))
t0 = time.time(); m.train(); ema = None
for s in range(STEPS):
    for g in opt.param_groups: g["lr"] = sched(s)
    tot = 0.0
    for a in range(ACC):
        idx = range((s * ACC + a) * MB, (s * ACC + a + 1) * MB)
        x = torch.from_numpy(np.stack([row(i).astype(np.int64) for i in idx])).to(dev, non_blocking=True)
        loss = fwd_loss(x) / ACC
        loss.backward(); tot += loss.detach()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); tot = tot.item()
    ema = tot if ema is None else 0.98 * ema + 0.02 * tot
    if s % 100 == 0 or s == STEPS - 1:
        el = time.time() - t0; log(f"step {s} loss {tot:.4f} ema {ema:.4f} lr {sched(s):.2e} tok/s {(s + 1) * ROWS_STEP * SEQ / el:.0f} elapsed {el:.0f}s")
m.eval(); R = dict(arm=ARM, frac=FRAC, steps=STEPS, tokens=STEPS * ROWS_STEP * SEQ, train_s=round(time.time() - t0))
from tokenizers import Tokenizer
T = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
@torch.no_grad()
def bpb_rows(arr, nbytes=None):
    n = (len(arr) - 1) // SEQ; nll = 0.0; nt = 0
    for b in range(0, n, 32):
        x = torch.from_numpy(np.stack([arr[i * SEQ: i * SEQ + SEQ + 1].astype(np.int64) for i in range(b, min(n, b + 32))])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): lg = m(input_ids=x[:, :-1]).logits
        nll += torch.nn.functional.cross_entropy(lg.float().reshape(-1, 65536), x[:, 1:].reshape(-1), reduction="sum").item(); nt += x[:, 1:].numel()
    if nbytes is None: nbytes = len(T.decode(arr[:n * SEQ + 1].tolist()).encode())
    return round(nll / math.log(2) / nbytes, 4), round(nll / nt / math.log(2), 4)
R["val_bpb"] = {}
for f in sorted(glob.glob(f"{S1}/val/*.u16")):
    a = np.fromfile(f, dtype=np.uint16)[:1_000_000]; R["val_bpb"][os.path.basename(f)[:-4]] = bpb_rows(a)[0]
w = {"/opt/flag_eval/know_pilot/know_baseline/base_finewiki_en.jsonl": "finewiki", "/opt/flag_eval/synth_research/baseline/base_openstax.jsonl": "openstax",
     "/opt/flag_eval/synth_research/baseline/base_pes2o.jsonl": "pes2o", "/opt/flag_eval/know_pilot/know_baseline/base_cci4_zh.jsonl": "cci4_zh"}
R["ref_bpb"] = {}
for f, k in w.items():
    if not os.path.exists(f): continue
    docs = [json.loads(l)["text"] for l in open(f)][:600]; ids = []
    for d in docs: ids += [0] + T.encode(d, add_special_tokens=False).ids
    a = np.array(ids, dtype=np.uint16); R["ref_bpb"][k] = bpb_rows(a)[0]
log("BPB", json.dumps(R["val_bpb"]), json.dumps(R["ref_bpb"]))
hf = f"{O}/hf"; m.save_pretrained(hf, safe_serialization=True)
PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", eos_token="<|eot|>", bos_token="<|eot|>",
                        pad_token="<|eot|>").save_pretrained(hf)
del m, opt; torch.cuda.empty_cache()
import lm_eval
tasks = ["arc_easy", "arc_challenge", "sciq", "piqa", "hellaswag", "winogrande", "boolq", "openbookqa"]
res = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={hf},dtype=bfloat16", tasks=tasks, num_fewshot=0, batch_size=64)
R["lm"] = {}
for t in tasks:
    r = res["results"].get(t, {}); v = r.get("acc_norm,none", r.get("acc,none"))
    R["lm"][t] = round(100 * v, 2) if v is not None else None
vals = [v for v in R["lm"].values() if v is not None]; R["lm"]["avg8"] = round(sum(vals) / len(vals), 2) if vals else None
json.dump(R, open(f"{O}/result.json", "w"), indent=1); log("RESULT", json.dumps(R)); log("PROXY_DONE")
