#!/usr/bin/env python3
"""deepopt trace analyzer (CPU only): torch-profiler chrome traces of the owner/QuACK trainer, C config.

Per trace (one rank, one profiler window of N steps):
  * GPU span, busy (interval union), internal idle; idle gaps by size, and for 'cpu' windows whether the next kernel was
    launched after the gap opened (CPU/launch-bound) or before (dependency wait: NCCL, host sync, event).
  * Exclusive kernel categories (name based) and the top kernels.
  * Phases: dp_* record_function ranges of the main thread (cpu windows only). Each GPU op is assigned to the phase whose
    CPU range contains its launch (any thread: autograd launches from its own thread inside dp_bwd_*). Per phase: CPU wall,
    GPU summed time, GPU busy union inside the phase's GPU extent, and categories.
Categories are an attribution by kernel name, not a hardware counter measurement.
"""
import argparse, bisect, collections, json, math, sys
from pathlib import Path

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def union_us(iv):
    tot, end = 0.0, -math.inf
    for a, b in sorted(iv):
        if b > end:
            tot += b - max(a, end); end = b
    return tot


def category(n, c):
    lo = n.lower()
    if c == "gpu_memcpy": return "copy/memcpy"
    if c == "gpu_memset" or "FillFunctor" in n or "fused_new_zeros" in n or "zero_" in lo: return "init/zero_fill"
    if "nccl" in lo: return "comm/NCCL"
    if "flash" in lo and "bwd" in lo: return "attn/FA4_bwd"
    if "flash" in lo: return "attn/FA4_fwd"
    if n == "_gmm_fwd": return "gemm/expert_FP8_triton"
    if "quack" in lo or ("cutlass" in lo and ("gemm" in lo or "gmm" in lo) and "flash" not in lo): return "gemm/expert_FP8_quack"
    if "deep_gemm" in lo or "sm100_bf16" in lo: return "gemm/expert_BF16_wgrad_deepgemm"
    if "nvjet" in n:
        return "gemm/nvjet_MXFP8" if ("_qq" in n or "mxf8" in lo or "e4m3" in lo) else "gemm/nvjet_BF16"
    if "gemm" in lo or "splitKreduce" in n or "cutlass" in lo or "xmma" in lo or "sm90_" in lo or "sm100_" in lo: return "gemm/other"
    if "transformer_engine" in n and ("quantize" in lo or "cast" in lo): return "quant/TE"
    if "transformer_engine" in n: return "other/TE_misc"
    if n == "_quant_rows": return "quant/expert_weights"
    if n in {"_gather_quant", "_swiglu_quant", "_bwd_recompute", "_swiglu_bwd_quant"}: return "expert/fused_quant_pointwise"
    if n in {"_gather2", "_combine_rows_tiled", "_combine_rows", "_gather_bf16", "_reduce2"} or "gather_pad" in lo: return "expert/gather_combine"
    if n in {"_pre", "_upd", "_rowsq", "_scale"} or "FusedAdam" in n or "adam" in lo: return "opt/pointwise"
    if "copy_kernel" in n or "CopyFunctor" in n: return "copy/native_cast_layout"
    if n.startswith("triton_") and "to_copy" in n and not any(x in n for x in ("add", "mul", "sum", "sigmoid", "index", "mm", "red", "per")):
        return "copy/compiled_cast_layout"
    if n in {"_forward", "_backward", "_reduce_partials", "_reduce_final"}: return "norm/QK_RMSNorm_RoPE"
    if "rms_norm" in lo or "layer_norm" in lo or "GammaBeta" in n or "rsqrt" in lo: return "norm/other"
    if "CUDAFunctor_add<float>" in n: return "pointwise/native_fp32_add"
    if "CUDAFunctor_add" in n: return "pointwise/native_bf16_add"
    if "topk" in lo or "radix" in lo or "sort" in lo or "histogram" in lo or "scan" in lo or "cub::" in n: return "route/sort_topk_hist"
    if n in {"_write_grad", "_partial_stats"} or "softcap" in lo or "_ce_" in lo: return "loss/CE"
    if "reduce_kernel" in n: return "reduce/native"
    if n.startswith("triton_red") or n.startswith("triton_per"): return "pointwise/compiled_reduction"
    if n.startswith("triton_") or "elementwise" in n or "vectorized" in lo: return "pointwise/other"
    if n.startswith("_"): return "pointwise/custom_triton"
    return "other/unclassified"


def load(path):
    t = json.loads(Path(path).read_bytes())
    return t["traceEvents"]


def analyze(path, top=60, gap_min_us=20.0):
    ev = load(path)
    gpu = sorted((e for e in ev if e.get("cat") in GPU_CATS and e.get("ph") == "X"), key=lambda e: e["ts"])
    if not gpu:
        return dict(trace=str(path), error="no GPU events")
    start, end = gpu[0]["ts"], max(e["ts"] + e["dur"] for e in gpu)
    busy = union_us([(e["ts"], e["ts"] + e["dur"]) for e in gpu])
    summed = math.fsum(e["dur"] for e in gpu)
    # CPU launch times by correlation id
    launch = {}
    for e in ev:
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and e.get("ph") == "X":
            cid = e.get("args", {}).get("correlation")
            if cid is not None:
                launch[cid] = e["ts"]
    has_cpu = bool(launch)
    # gaps on the merged GPU timeline
    gaps, cur_end, prev = [], start, None
    for e in gpu:
        if e["ts"] > cur_end + gap_min_us and prev is not None:
            cid = e.get("args", {}).get("correlation")
            lt = launch.get(cid)
            kind = "unknown" if lt is None else ("launch_late" if lt > cur_end else "dependency_wait")
            gaps.append(dict(start=cur_end, dur=e["ts"] - cur_end, before=prev["name"][:80], after=e["name"][:80], kind=kind,
                             launch_lag_us=None if lt is None else round(e["ts"] - lt, 1)))
        if e["ts"] + e["dur"] > cur_end:
            cur_end = e["ts"] + e["dur"]; prev = e
    hist = collections.Counter()
    for g in gaps:
        b = "20-100us" if g["dur"] < 100 else "0.1-1ms" if g["dur"] < 1000 else "1-10ms" if g["dur"] < 10000 else ">10ms"
        hist[b] += g["dur"]
    gap_kind = collections.Counter()
    for g in gaps:
        gap_kind[g["kind"]] += g["dur"]
    cats = collections.defaultdict(lambda: [0, 0.0])
    names = collections.defaultdict(lambda: [0, 0.0])
    for e in gpu:
        c = category(e["name"], e["cat"]); cats[c][0] += 1; cats[c][1] += e["dur"]
        names[e["name"]][0] += 1; names[e["name"]][1] += e["dur"]
    out = dict(trace=str(path), gpu_events=len(gpu), span_s=(end - start) / 1e6, busy_s=busy / 1e6, idle_frac=1 - busy / (end - start),
               summed_s=summed / 1e6, gaps_over_min=len(gaps), gap_total_s=math.fsum(g["dur"] for g in gaps) / 1e6,
               gap_hist_s={k: v / 1e6 for k, v in sorted(hist.items())}, gap_kind_s={k: v / 1e6 for k, v in gap_kind.items()},
               largest_gaps=[dict(g, start=round((g["start"] - start) / 1e3, 3), dur=round(g["dur"], 1)) for g in sorted(gaps, key=lambda g: -g["dur"])[:25]],
               categories=sorted(([k, v[0], round(v[1] / 1e6, 5), round(v[1] / summed, 4)] for k, v in cats.items()), key=lambda r: -r[2]),
               top_kernels=sorted(([k[:140], v[0], round(v[1] / 1e6, 5), round(v[1] / summed, 4), category(k, 'kernel')] for k, v in names.items()), key=lambda r: -r[2])[:top])
    # phases (cpu windows)
    ann = [e for e in ev if e.get("cat") == "user_annotation" and e.get("ph") == "X" and str(e.get("name", "")).startswith("dp_")]
    if ann and has_cpu:
        ann.sort(key=lambda e: e["ts"])
        # innermost-first: sort by duration so nested (dp_shadow_sync inside nothing; dp_fwd etc. top level) resolve
        starts = [a["ts"] for a in ann]
        phase_of = {}
        for e in gpu:
            cid = e.get("args", {}).get("correlation"); lt = launch.get(cid)
            if lt is None: continue
            i = bisect.bisect_right(starts, lt) - 1
            ph = "unannotated"
            # walk back a little to find a containing range (ranges are sequential on the main thread)
            for j in range(i, max(-1, i - 4), -1):
                a = ann[j]
                if a["ts"] <= lt <= a["ts"] + a["dur"]:
                    ph = a["name"]; break
            phase_of[id(e)] = ph
        import re
        norm = lambda n: re.sub(r"_m\d+$", lambda m: m.group(0), n)
        per = collections.defaultdict(lambda: dict(cpu_us=0.0, n=0, gpu_summed=0.0, iv=[], cats=collections.Counter()))
        for a in ann:
            p = per[a["name"]]; p["cpu_us"] += a["dur"]; p["n"] += 1
        for e in gpu:
            ph = phase_of.get(id(e), "no_launch_record")
            p = per[ph]; p["gpu_summed"] += e["dur"]; p["iv"].append((e["ts"], e["ts"] + e["dur"]))
            p["cats"][category(e["name"], e["cat"])] += e["dur"]
        phases = {}
        for k, p in per.items():
            phases[k] = dict(count=p["n"], cpu_wall_s=round(p["cpu_us"] / 1e6, 5), gpu_summed_s=round(p["gpu_summed"] / 1e6, 5),
                             gpu_busy_s=round(union_us(p["iv"]) / 1e6, 5),
                             top_cats=[[c, round(v / 1e6, 5)] for c, v in p["cats"].most_common(8)])
        out["phases"] = dict(sorted(phases.items(), key=lambda kv: -kv[1]["gpu_summed_s"]))
        # gaps per phase of the next kernel
        gp = collections.Counter()
        for g in gaps:
            pass
        out["has_cpu"] = True
    # CPU op attribution of the top kernels (cpu windows): the CPU op stack (same thread) at each kernel's launch
    if has_cpu:
        ops = collections.defaultdict(list)
        for e in ev:
            if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation", "python_function"):
                ops[e.get("tid")].append(e)
        launches = collections.defaultdict(list)
        for e in ev:
            if e.get("cat") in ("cuda_runtime", "cuda_driver") and e.get("ph") == "X":
                cid = e.get("args", {}).get("correlation")
                if cid is not None:
                    launches[e.get("tid")].append((e["ts"], cid))
        stack_of = {}
        for tid, ls in launches.items():
            ol = sorted(ops.get(tid, []), key=lambda o: (o["ts"], -o["dur"]))
            ls.sort(); st = []; j = 0
            for ts, cid in ls:
                while j < len(ol) and ol[j]["ts"] <= ts:
                    while st and st[-1]["ts"] + st[-1]["dur"] < ol[j]["ts"]:
                        st.pop()
                    st.append(ol[j]); j += 1
                while st and st[-1]["ts"] + st[-1]["dur"] < ts:
                    st.pop()
                live = [o["name"] for o in st if o["ts"] + o["dur"] >= ts]
                stack_of[cid] = live
        attrib = collections.defaultdict(collections.Counter)
        tot = collections.Counter()
        for e in gpu:
            cid = e.get("args", {}).get("correlation"); s = stack_of.get(cid)
            if s is None: continue
            keep = [n for n in s if not n.startswith("dp_")]
            outer = next((n for n in keep if n.startswith("autograd::engine") or "Backward" in n or n.startswith("CompiledFunction")
                          or n.startswith("Torch-Compiled") or n.startswith("## ")), keep[0] if keep else "?")
            inner = keep[-1] if keep else "?"
            key = e["name"][:90]
            attrib[key][f"{outer[:70]} > {inner[:50]}"] += e["dur"]; tot[key] += e["dur"]
        out["attribution"] = [dict(kernel=k, seconds=round(v / 1e6, 5), stacks=[[s, round(d / 1e6, 5)] for s, d in attrib[k].most_common(4)])
                              for k, v in tot.most_common(45)]
    # optimizer window by kernel names
    pre = [e for e in gpu if e["name"] == "_pre"]; upd = [e for e in gpu if e["name"] == "_upd"]
    if pre and upd:
        out["muon_window"] = dict(n_pre=len(pre), first_pre_to_last_upd_s=(max(e["ts"] + e["dur"] for e in upd) - min(e["ts"] for e in pre)) / 1e6)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("traces", nargs="+")
    ap.add_argument("--steps", type=int, default=2)
    a = ap.parse_args()
    assert union_us([(0, 10), (1, 2), (11, 14)]) == 13
    rep = dict(method=__doc__, steps_per_window=a.steps, ranks=[analyze(p) for p in a.traces])
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    for r in rep["ranks"]:
        print(json.dumps({k: r.get(k) for k in ("trace", "gpu_events", "span_s", "busy_s", "idle_frac", "gap_total_s", "gap_hist_s", "gap_kind_s", "muon_window")}))
        for row in r.get("categories", [])[:30]:
            print("   ", row)


if __name__ == "__main__":
    main()
