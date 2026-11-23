"""dailies: single-GPU A/B of Keyframe compute variants from a real checkpoint (throughput + loss parity).

Every variant restarts from the same worker checkpoint and reads the same token stream, so per-step training loss is
directly comparable. Writes <out>/dailies_<tag>.json. Starts no DiLoCo traffic and writes no checkpoints.
  python keyframe_dailies.py --ckpt W.pt --data REEL --val VALDIR --steps 40 --fp8 dense,moe --tag fp8_all
"""
import os, sys, json, time, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import keyframe_train_next as kt

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="")                 # empty: fresh init (bit-identical across variants)
ap.add_argument("--warmup", type=int, default=0)        # linear LR warmup steps (fresh-init runs)
ap.add_argument("--data", required=True)
ap.add_argument("--data_rank", type=int, default=0)
ap.add_argument("--data_world", type=int, default=1)
ap.add_argument("--val", required=True)
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--micro_bs", type=int, default=4)
ap.add_argument("--accum", type=int, default=32)
ap.add_argument("--ckpt_layers", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--emb_lr", type=float, default=5e-3)
ap.add_argument("--fp8", default="")
ap.add_argument("--tag", required=True)
ap.add_argument("--out", default="/workspace/keyframe/runs/dailies")
ap.add_argument("--profile", type=int, default=1)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for p in filter(None, a.fp8.split(",")):
    kt.FP8[p] = True
torch.backends.cuda.matmul.allow_tf32 = True
c = kt.Cfg()
model = kt.Model(c).cuda()
for b in model.blocks:
    b.compile(dynamic=False)
muon_p, adam_p, adam_nowd = [], [], []
for n, p in model.named_parameters():
    if n.startswith("emb") or n.startswith("head"):
        continue
    (muon_p if p.dim() >= 2 and not n.endswith("router") else adam_p if p.dim() >= 2 else adam_nowd).append(p)
opt_muon = kt.Muon(muon_p, lr=a.lr)
opt_adam = torch.optim.AdamW([dict(params=[model.emb.weight], lr=a.emb_lr, weight_decay=0.0),
                              dict(params=[model.head.weight], lr=a.lr, weight_decay=0.1),
                              dict(params=adam_p, lr=a.lr * 0.1, weight_decay=0.0),
                              dict(params=adam_nowd, lr=a.lr, weight_decay=0.0)], betas=(0.9, 0.95), eps=1e-10, fused=True)
if a.ckpt:
    sd = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(sd["model"]); opt_muon.load_state_dict(sd["opt_muon"]); opt_adam.load_state_dict(sd["opt_adam"])
    st = dict(sd["loader"]); st["root"] = a.data
    start_step = sd["step"]; del sd
else:
    model.init_weights(); st = None; start_step = 0
for g in opt_muon.param_groups:
    g["momentum"] = 0.95
for g in opt_muon.param_groups + opt_adam.param_groups:
    g["base_lr"] = g["lr"]
loader = kt.Loader(a.data, a.micro_bs, c.seq, a.data_rank, a.data_world, st)
moes = [b.ffn for b in model.blocks if b.is_moe]
val = kt.load_val(a.val, a.micro_bs * c.seq, 2)
n_tok = a.micro_bs * c.seq


def train_step():
    tot = torch.zeros((), device="cuda")
    for _ in range(a.accum):
        x, y = loader.next()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, aux = model(x, y, kt.make_masks(x, c), ckpt_layers=a.ckpt_layers)
        ((loss + aux) / a.accum).backward()
        tot += loss.detach() / a.accum
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt_muon.step(); opt_adam.step()
    opt_muon.zero_grad(set_to_none=False); opt_adam.zero_grad(set_to_none=False)
    with torch.no_grad():
        for m in moes:
            l = m.load
            m.bias.add_(2e-3 * torch.sign(l.mean() - l)); m.load.zero_()
    return tot.item()


@torch.no_grad()
def evaluate():
    model.eval(); per = {}
    for name, v in val.items():
        ls = []
        for i in range((len(v) - 1) // n_tok):
            buf = torch.from_numpy(v[i * n_tok:(i + 1) * n_tok + 1].astype(np.int64)).cuda()
            x, y = buf[:-1].view(a.micro_bs, c.seq), buf[1:].view(a.micro_bs, c.seq)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ls.append(model(x, y, kt.make_masks(x, c))[0].item())
        per[name] = round(sum(ls) / len(ls), 4)
    for m in moes:
        m.load.zero_()
    model.train()
    return round(sum(per.values()) / len(per), 4), per


rec = dict(tag=a.tag, fp8=a.fp8, ckpt=a.ckpt, start_step=start_step, micro_bs=a.micro_bs, accum=a.accum,
           alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), losses=[], step_s=[])
for i in range(a.steps):
    f = min(1.0, (i + 1) / a.warmup) if a.warmup else 1.0
    for g in opt_muon.param_groups + opt_adam.param_groups:
        g["lr"] = g["base_lr"] * f
    torch.cuda.synchronize(); t0 = time.time()
    rec["losses"].append(round(train_step(), 4))
    torch.cuda.synchronize(); rec["step_s"].append(round(time.time() - t0, 3))
    print(f"[{a.tag}] step {i} loss {rec['losses'][-1]} {rec['step_s'][-1]}s", flush=True)
tail = rec["step_s"][3:]
rec["tok_s"] = int(a.accum * n_tok / (sum(tail) / len(tail)))
rec["mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
rec["val_loss"], rec["val_by_source"] = evaluate()
if a.profile:
    from torch.profiler import profile, ProfilerActivity
    x, y = loader.next()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, aux = model(x, y, kt.make_masks(x, c))
        (loss + aux).backward(); torch.cuda.synchronize()
    opt_muon.zero_grad(); opt_adam.zero_grad()
    cats, tot = collections.Counter(), 0.0
    for e in prof.key_averages():
        t = e.device_time_total
        if t <= 0:
            continue
        k = e.key.lower(); tot += t
        cat = ("gemm_fp8" if "f8" in k or "fp8" in k or "e4m3" in k else
               "grouped_gemm" if "group" in k else
               "gemm" if any(s in k for s in ("gemm", "sm90_xmma", "cutlass", "nvjet", "cublas")) else
               "attention" if "flex" in k or "attention" in k else
               "triton_fused" if "triton" in k else
               "index/sort" if any(s in k for s in ("index", "sort", "gather", "scatter", "histc")) else "other")
        cats[cat] += t
    rec["profile_pct"] = {k: round(100 * v / tot, 1) for k, v in cats.most_common()}
    rec["profile_top"] = [(e.key[:80], round(e.device_time_total / 1e3, 1)) for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:15]]
json.dump(rec, open(f"{a.out}/dailies_{a.tag}.json", "w"), indent=1)
print(json.dumps({k: rec[k] for k in ("tag", "tok_s", "mem_GB", "val_loss")} | {"last5": rec["losses"][-5:], "profile": rec.get("profile_pct")}), flush=True)
