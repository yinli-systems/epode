"""unibench: one evaluation of any checkpoint -- a Keyframe take5-v3 checkpoint or a Hugging Face causal LM -- on the same
items with the same scoring, so Keyframe and every open small model land in one table.

  python unibench.py --model kf:/root/keyframe/runs/keyframe_take5/keyframe_final.pt --out OUT.json
  python unibench.py --model hf:/dev/shm/m/Qwen__Qwen2.5-3B --name Qwen/Qwen2.5-3B --out OUT.json [--tasks mc,gen,code]

Tasks (one GPU per process; run one process per GPU for throughput):
  mc    the in-training benchmark set (keyframe_evalset_v4.json, 28,157 items: HellaSwag, ARC-E/C, PIQA, WinoGrande,
        BoolQ, OBQA, SciQ, MMLU / C-Eval letter and cloze). Zero-shot log-prob of each choice's continuation; norm items
        compare log-prob per character (tokenizer-independent), exactly as score_items() in the trainer.
  gen   GSM8K (1319, 8-shot) and MATH-500 (496, 4-shot) greedy, prompts / stop / max_new / answer checks of GenBench.
  code  HumanEval (164, 0-shot) and MBPP (500 test, 3-shot from the prompt split) greedy pass@1; every program runs in
        its own subprocess with a timeout, memory limit and the destructive os / shutil / subprocess calls disabled.
Keyframe goes through the trainer's own Bench / GenBench code (the reference), HF models through transformers with
native architectures only (no trust_remote_code)."""
import os, sys, json, time, argparse, collections, tempfile, subprocess, concurrent.futures as cf
import torch, torch.nn.functional as F
sys.path.insert(0, "/root/keyframe")
import keyframe_train_take5_v3 as K

B = "/root/keyframe"
EVALSET, GENSET = f"{B}/keyframe_evalset_v4.json", f"{B}/keyframe_genevalset_v2.json"
CODESET = os.environ.get("UNIBENCH_CODESET", "/workspace/video-model/keyframe/eval_logs/unibench/codeset.json")
HE_STOP = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]  # Codex paper stop sequences for HumanEval completions
MBPP_STOP = ["[DONE]"]


# ---------------------------------------------------------------- adapters
class KF:
    """Keyframe take5-v3: outer (theta), worker or keyframe_final.pt; blocks compiled with fixed shapes as in training."""

    def __init__(s, ckpt):
        s.c = K.Cfg(); m = K.Model(s.c)
        sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        with torch.no_grad():
            if "theta" in sd:
                th, o = sd["theta"], 0
                for t in [p for p in m.parameters()] + [x.bias for x in m.modules() if isinstance(x, K.MoE)]:
                    t.copy_(th[o:o + t.numel()].view(t.shape)); o += t.numel()
                assert o == th.numel()
            elif "weights" in sd:
                m.load_state_dict(sd["weights"])
            else:
                m.load_state_dict(sd["model"])
        # Use the RoPE configuration saved alongside long-context weights.
        rope = dict(sd.get("rope") or {})
        del sd
        from video_model_rope import apply_rope_meta
        if rope:
            m = apply_rope_meta(m, rope, s.c.seq)
        s.m = m.cuda()
        for b in s.m.blocks:
            b.compile(dynamic=False)
        import tiktoken
        s.enc = tiktoken.get_encoding("cl100k_base")

    def mc(s, path):
        bench = K.Bench(path, min(s.c.seq, 4096))
        return bench.run(s.m, s.c, 0, 1, 2), bench.diag

    @torch.no_grad()
    def generate(s, prompts, stops, max_new, bs=96, budget=96_000):
        """Greedy with a KV cache (prefill once, then one token per step). Rows are left-padded with EOT: every prompt
        starts with EOT, so the doc mask keeps padding out of attention, and RoPE only sees relative positions. Same
        sub-modules and bf16 autocast as Model.hidden; attention via SDPA with the doc-causal / sliding-window masks.
        Batches sized by tokens (rows * (longest prompt + max_new) <= budget); an out-of-memory batch is halved."""
        toks = [[K.EOT] + s.enc.encode_ordinary(p) for p in prompts]
        out = [None] * len(toks)
        order = sorted(range(len(toks)), key=lambda i: -len(toks[i]))
        i = 0
        while i < len(order):
            n = max(1, min(bs, budget // (len(toks[order[i]]) + max_new)))
            s._kv_rows(toks, order[i:i + n], stops, max_new, out); i += n
        torch.cuda.empty_cache()
        return [cut(t, stops) for t in out]

    def _kv_rows(s, toks, rows, stops, max_new, out):
        oom = False
        try:
            s._kv_batch(toks, rows, stops, max_new, out)
        except torch.OutOfMemoryError:
            if len(rows) == 1:
                raise
            oom = True  # retry outside the except block so the failed batch's tensors are freed first
        if oom:
            torch.cuda.empty_cache(); h = len(rows) // 2
            s._kv_rows(toks, rows[:h], stops, max_new, out); s._kv_rows(toks, rows[h:], stops, max_new, out)

    @torch.no_grad()
    def _kv_batch(s, toks, rows, stops, max_new, out):
        m, c = s.m, s.c
        m.eval()
        W = m.head.weight
        H, KV, D = c.n_head, c.n_kv, c.head_dim
        Bn = len(rows); T = max(len(toks[r]) for r in rows); S = T + max_new
        assert S <= c.seq, (S, c.seq)
        x = torch.full((Bn, T), K.EOT, dtype=torch.long)
        for b, r in enumerate(rows):
            x[b, T - len(toks[r]):] = torch.tensor(toks[r])
        x = x.cuda()
        docs = torch.zeros((Bn, S), dtype=torch.long, device="cuda"); docs[:, :T] = (x == K.EOT).cumsum(1)
        kc = [torch.zeros((Bn, KV, S, D), dtype=torch.bfloat16, device="cuda") for _ in m.blocks]
        vc = [torch.zeros((Bn, KV, S, D), dtype=torch.bfloat16, device="cuda") for _ in m.blocks]
        pos_all = torch.arange(S, device="cuda")

        def layers(h, p0, n):
            """Run all blocks on h (Bn, n, d) at positions p0..p0+n-1, filling the caches; attends to 0..p0+n-1."""
            qp = pos_all[p0:p0 + n]; kp = pos_all[:p0 + n]
            same = docs[:, p0:p0 + n, None] == docs[:, None, :p0 + n]
            causal = (qp[:, None] >= kp[None, :])[None]
            v1 = None
            for li, b in enumerate(m.blocks):
                a = b.attn; cos, sin = m._rope(b)
                z = b.n1(h)
                q, g = K.lin(z, a.wqg.weight).split(H * D, -1)
                k, v = K.lin(z, a.wkv.weight).split(KV * D, -1)
                cs, sn = cos[p0:p0 + n], sin[p0:p0 + n]
                q = rope_at(a.qn(q.view(Bn, n, H, D)), cs, sn)
                k = rope_at(a.kn(k.view(Bn, n, KV, D)), cs, sn)
                v = v.view(Bn, n, KV, D)
                if v1 is None:
                    v1 = v
                else:
                    v = torch.lerp(v.float(), v1.float(), a.lam)
                kc[li][:, :, p0:p0 + n] = k.transpose(1, 2).bfloat16(); vc[li][:, :, p0:p0 + n] = v.transpose(1, 2).bfloat16()
                msk = same & causal if b.is_global else same & causal & ((qp[:, None] - kp[None, :]) < c.window)[None]
                y = F.scaled_dot_product_attention(q.transpose(1, 2).bfloat16(), kc[li][:, :, :p0 + n], vc[li][:, :, :p0 + n],
                                                   attn_mask=msk[:, None], enable_gqa=True)
                y = y.transpose(1, 2).reshape(Bn, n, -1) * torch.sigmoid(g)
                h = h + K.lin(y, a.wo.weight)
                f = b.ffn(b.n2(h))
                h = h + (f[0] if b.is_moe else f)
            return m.norm(h)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            hN = layers(m.emb(x), 0, T)
        nxt = F.linear(hN[:, -1].float(), W.float()).argmax(-1)
        gen = torch.full((Bn, max_new), K.EOT, dtype=torch.long, device="cuda")
        done = torch.zeros(Bn, dtype=torch.bool, device="cuda")
        for t in range(max_new):
            gen[:, t] = torch.where(done, torch.full_like(nxt, K.EOT), nxt)
            done |= nxt == K.EOT
            if t % 16 == 15:
                for b in range(Bn):
                    if not done[b] and any(z in s.enc.decode(gen[b, :t + 1].tolist()) for z in stops):
                        done[b] = True
            if done.all() or t == max_new - 1:
                break
            p = T + t
            docs[:, p] = docs[:, p - 1] + (gen[:, t] == K.EOT).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hN = layers(m.emb(gen[:, t:t + 1]), p, 1)
            nxt = F.linear(hN[:, -1].float(), W.float()).argmax(-1)
        for b, r in enumerate(rows):
            out[r] = s.enc.decode([v for v in gen[b].tolist() if v != K.EOT])
        del kc, vc


    def generate_ref(s, prompts, stops, max_new, bs=32):
        """Reference: greedy with fixed [B, L] shapes and a full forward per token (GenBench.run's loop, several stop
        strings). Kept to validate generate() against."""
        s.m.eval()
        W = s.m.head.weight
        toks = [[K.EOT] + s.enc.encode_ordinary(p) for p in prompts]
        L = -(-(max(len(t) for t in toks) + max_new) // 256) * 256
        out = [None] * len(toks)
        order = sorted(range(len(toks)), key=lambda i: -len(toks[i]))
        with torch.no_grad():
            for i in range(0, len(order), bs):
                rows = order[i:i + bs]
                x = torch.full((bs, L), K.EOT, dtype=torch.long)
                lens = [len(toks[r]) for r in rows] + [1] * (bs - len(rows))
                for b, r in enumerate(rows):
                    x[b, :lens[b]] = torch.tensor(toks[r])
                x = x.cuda(); ln = torch.tensor(lens, device="cuda"); start = ln.clone()
                done = torch.zeros(bs, dtype=torch.bool, device="cuda"); done[len(rows):] = True
                ar = torch.arange(bs, device="cuda")
                for step in range(max_new):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        h = s.m.hidden(x, K.make_masks(x, s.c))
                    nxt = F.linear(h[ar, ln - 1].float(), W.float()).argmax(-1)
                    live = ~done & (ln < L)
                    x[ar[live], ln[live]] = nxt[live]
                    ln = torch.where(live, ln + 1, ln)
                    done |= (nxt == K.EOT) | (ln >= L)
                    if step % 16 == 15 or done.all():
                        for b in range(len(rows)):
                            if not done[b]:
                                t = s.enc.decode(x[b, start[b]:ln[b]].tolist())
                                if any(z in t for z in stops):
                                    done[b] = True
                    if done.all():
                        break
                for b, r in enumerate(rows):
                    out[r] = s.enc.decode([v for v in x[b, start[b]:ln[b]].tolist() if v != K.EOT])
                del h
        torch.cuda.empty_cache()
        return [cut(t, stops) for t in out]


class HF:
    """transformers causal LM in bf16 (sdpa). The model's own tokenizer, with the special tokens it prepends by config."""

    def __init__(s, path):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        s.tok = AutoTokenizer.from_pretrained(path)
        try:
            s.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
        except ValueError:  # e.g. Gemma 2 (attention logit soft-capping): no SDPA path
            s.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager")
        s.m = s.m.cuda().eval()
        a, b = s.tok("x").input_ids, s.tok("x", add_special_tokens=False).input_ids
        s.pre = a[:len(a) - len(b)] if a[len(a) - len(b):] == b else []  # leading specials only (e.g. BOS), never a trailing EOS
        s.pad = s.tok.pad_token_id if s.tok.pad_token_id is not None else (s.tok.eos_token_id or 0)

    def enc(s, t):
        return s.tok(t, add_special_tokens=False).input_ids

    @torch.no_grad()
    def mc(s, path, max_seg=1024, budget=12288):
        items = json.load(open(path))
        segs = []  # (item, choice, ids, n_ctx, chars): context / continuation split as lm-eval (encode both, split at context)
        for ii, it in enumerate(items):
            for ci, (ctx, cont) in enumerate(it["choices"]):
                whole, a = s.enc(ctx + cont), s.enc(ctx)
                if whole[:len(a)] != a:  # merge across the boundary: fall back to separate encodings
                    whole = a + s.enc(cont)
                b = whole[len(a):] or s.enc(cont)
                a = a[-(max_seg - len(s.pre) - len(b)):] if len(s.pre) + len(a) + len(b) > max_seg else a
                segs.append((ii, ci, s.pre + a + b, len(s.pre) + len(a), max(1, len(cont))))
        order = sorted(range(len(segs)), key=lambda k: -len(segs[k][2]))
        score = [0.0] * len(segs)
        i = 0
        while i < len(order):
            T = len(segs[order[i]][2]); n = max(1, min(256, budget // T))
            grp = order[i:i + n]; i += n
            x = torch.full((len(grp), T), s.pad, dtype=torch.long); am = torch.zeros((len(grp), T), dtype=torch.long)
            for r, k in enumerate(grp):
                ids = segs[k][2]; x[r, :len(ids)] = torch.tensor(ids); am[r, :len(ids)] = 1
            lg = s.m(input_ids=x.cuda(), attention_mask=am.cuda()).logits
            for r, k in enumerate(grp):
                _, _, ids, nc, _ = segs[k]
                pos = torch.arange(max(nc, 1) - 1, len(ids) - 1, device="cuda")
                tgt = torch.tensor(ids, device="cuda")[pos + 1]
                score[k] = torch.log_softmax(lg[r, pos].float(), -1).gather(-1, tgt[:, None]).sum().item()
            del lg
        sc = collections.defaultdict(dict)
        for k, (ii, ci, ids, nc, chars) in enumerate(segs):
            sc[ii][ci] = (score[k], chars)
        return K.score_items(items, sc)

    @torch.no_grad()
    def generate(s, prompts, stops, max_new, bs=128, budget=160_000):
        """Batches sized by tokens: rows * (longest prompt + max_new) <= budget (long few-shot prompts such as MBPP's get
        small batches); a batch that still runs out of memory is split in half and retried."""
        s.tok.padding_side = "left"
        enc = [s.pre + s.enc(p) for p in prompts]
        order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
        out = [None] * len(enc)

        def run(rows):
            T = max(len(enc[r]) for r in rows)
            x = torch.full((len(rows), T), s.pad, dtype=torch.long); am = torch.zeros_like(x)
            for b, r in enumerate(rows):
                x[b, T - len(enc[r]):] = torch.tensor(enc[r]); am[b, T - len(enc[r]):] = 1
            oom = False
            try:
                g = s.m.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, stop_strings=stops, tokenizer=s.tok, pad_token_id=s.pad)
            except torch.OutOfMemoryError:
                if len(rows) == 1:
                    raise
                oom = True  # split outside the except block: the traceback still holds the failed forward's tensors
            if oom:
                del x, am; torch.cuda.empty_cache()
                h = len(rows) // 2; run(rows[:h]); run(rows[h:]); return
            for b, r in enumerate(rows):
                out[r] = s.tok.decode(g[b, T:], skip_special_tokens=True)
            del g

        # per-model overrides: UNIBENCH_GEN_BS=1 for hybrids whose batched left-padded generate breaks (Falcon-H1 mask
        # shape error), a smaller UNIBENCH_GEN_BUDGET for models whose generate cache does not fit (Zamba2-2.7B OOM)
        bs = int(os.environ.get("UNIBENCH_GEN_BS", bs)); budget = int(os.environ.get("UNIBENCH_GEN_BUDGET", budget))
        eqlen = os.environ.get("UNIBENCH_GEN_EQLEN") == "1"   # batch only prompts of identical length: no padding at all,
        i = 0                                                 # same outputs as one-by-one (Falcon-H1), ~10x faster
        while i < len(order):
            n = max(1, min(bs, budget // (len(enc[order[i]]) + max_new)))
            if eqlen:
                L0 = len(enc[order[i]]); j = i
                while j < len(order) and j - i < n and len(enc[order[j]]) == L0: j += 1
                n = j - i
            run(order[i:i + n]); i += n
        torch.cuda.empty_cache()
        return [cut(t, stops) for t in out]


def rope_at(x, cos, sin):  # K.apply_rope with explicit position rows (cos / sin already sliced to the positions)
    x1, x2 = x.float().chunk(2, -1)
    cos, sin = cos[None, :, None], sin[None, :, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def cut(t, stops):
    for z in stops:
        j = t.find(z)
        if j >= 0:
            t = t[:j]
    return t


# ---------------------------------------------------------------- tasks
def run_gen(m):
    d = json.load(open(GENSET)); res, shown = {}, {}
    for name in ("gsm8k", "math500"):
        t = d[name]
        outs = m.generate([t["prefix"] + i["q"] for i in t["items"]], [t["stop"]], t["max_new"])
        ok = []
        for o, i in zip(outs, t["items"]):
            if name == "gsm8k":
                a, b = K._num(K.gsm_extract(o)), K._num(i["gold"])
                ok.append(a is not None and b is not None and abs(a - b) < 1e-6 * max(1.0, abs(b)))
            else:
                ok.append(K.math_norm(K.last_boxed(o)) == K.math_norm(i["gold"]))
        res[name] = round(100 * sum(ok) / len(ok), 2); res[name + "_n"] = len(ok)
        shown[name] = [dict(gold=i["gold"], ok=k, out=o[-300:]) for o, i, k in list(zip(outs, t["items"], ok))[:3]]
    return res, shown


GUARD = """
import os as _o, shutil as _s, subprocess as _sp, builtins as _b, sys as _y
for _n in ("kill","system","putenv","remove","removedirs","rmdir","fchdir","setuid","fork","forkpty","killpg","rename",
           "renames","truncate","replace","unlink","fchmod","fchown","chmod","chown","chroot","lchown","execv","execve","spawnv"):
    if hasattr(_o, _n): setattr(_o, _n, None)
for _n in ("rmtree","move","chown"): setattr(_s, _n, None)
_sp.Popen = None
"""


def run_program(src, timeout):
    """True if the program exits 0 within timeout; own process, temp cwd, 4 GB address space, destructive calls disabled."""
    import resource
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "p.py")
        open(f, "w").write(GUARD + "\n" + src)
        def lim():
            resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); os.setsid()
        try:
            p = subprocess.run([sys.executable, "-I", f], cwd=d, timeout=timeout, capture_output=True, preexec_fn=lim,
                               env={"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0"})
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def nl(x):
    """MBPP's reference code uses \\r\\n line endings; Keyframe's data pipeline maps \\r\\n -> \\n, so its \\r tokens were
    never trained and a prompt full of them derails generation at every line end. Same normalization for all models."""
    if isinstance(x, str):
        return x.replace("\r\n", "\n").replace("\r", "\n")
    if isinstance(x, list):
        return [nl(v) for v in x]
    if isinstance(x, dict):
        return {k: nl(v) for k, v in x.items()}
    return x


def run_code(m):
    cs = nl(json.load(open(CODESET))); res, shown = {}, {}
    he = cs["humaneval"]
    outs = m.generate([p["prompt"] for p in he], HE_STOP, 512)
    progs = [p["prompt"] + o + "\n\n" + p["test"] + f"\ncheck({p['entry_point']})\n" for p, o in zip(he, outs)]
    mb = cs["mbpp"]
    shots = "".join(mbpp_prompt(e) + e["code"] + "\n[DONE]\n\n" for e in cs["mbpp_shots"])
    outs2 = m.generate([shots + mbpp_prompt(e) for e in mb], MBPP_STOP, 512)
    progs2 = [o + "\n\n" + (e.get("test_setup_code") or "") + "\n" + "\n".join(e["test_list"]) + "\n" for o, e in zip(outs2, mb)]
    with cf.ThreadPoolExecutor(48) as ex:
        ok = list(ex.map(lambda s_: run_program(s_, 15), progs)); ok2 = list(ex.map(lambda s_: run_program(s_, 15), progs2))
    res.update(humaneval=round(100 * sum(ok) / len(ok), 2), humaneval_n=len(ok), mbpp=round(100 * sum(ok2) / len(ok2), 2), mbpp_n=len(ok2))
    shown.update(humaneval=[dict(task=p["task_id"], ok=k, out=o[:300]) for p, o, k in list(zip(he, outs, ok))[:3]],
                 mbpp=[dict(task=e["task_id"], ok=k, out=o[:300]) for e, o, k in list(zip(mb, outs2, ok2))[:3]])
    return res, shown


def mbpp_prompt(e):
    return f"You are an expert Python programmer, and here is your task: {e['text']} Your code should pass these tests:\n\n" + "\n".join(e["test_list"]) + "\n[BEGIN]\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)   # kf:CKPT or hf:DIR
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="mc,gen,code")
    a = ap.parse_args()
    torch._dynamo.config.recompile_limit = 64
    kind, path = a.model.split(":", 1)
    t0 = time.time()
    m = KF(path) if kind == "kf" else HF(path)
    R = dict(model=a.name or path, kind=kind, load_s=round(time.time() - t0, 1), samples={})
    if os.path.exists(a.out + ".part"):  # resume: keep tasks a previous run already finished
        P = json.load(open(a.out + ".part"))
        if P.get("model") == R["model"]:
            R.update({k: v for k, v in P.items() if k not in ("load_s", "errors")}); R.setdefault("samples", {})
    if kind == "hf":
        R["params_B"] = round(sum(p.numel() for p in m.m.parameters()) / 1e9, 3)
    errors = {}
    for task in a.tasks.split(","):
        if task in R and task in ("mc", "gen", "code"):
            print(f"UNIBENCH {R['model']} {task} kept from previous run", flush=True); continue
        t1 = time.time()
        try:
            if task == "mc":
                res, diag = m.mc(EVALSET)
                R["mc"] = res; R["mc_diag"] = diag; R.update(K.avg8(res)); R["core_avg"] = K.core_avg(res)
            elif task == "gen":
                R["gen"], R["samples"]["gen"] = run_gen(m)
            elif task == "code":
                R["code"], R["samples"]["code"] = run_code(m)
        except Exception as e:  # one failing task must not lose the others
            errors[task] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"UNIBENCH {R['model']} {task} FAILED {errors[task]}", flush=True)
        torch.cuda.empty_cache()
        R[f"{task}_s"] = round(time.time() - t1, 1)
        json.dump(R, open(a.out + ".part", "w"), indent=1, ensure_ascii=False)
        print(f"UNIBENCH {R['model']} {task} {R[f'{task}_s']}s", json.dumps({k: v for k, v in R.items() if k in ('mc', 'gen', 'code', 'avg8')}), flush=True)
    if errors:  # incomplete: stays .part (the fleet retries it, resuming the finished tasks)
        R["errors"] = errors; json.dump(R, open(a.out + ".part", "w"), indent=1, ensure_ascii=False); sys.exit(1)
    os.replace(a.out + ".part", a.out)
