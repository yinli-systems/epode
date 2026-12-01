"""finalize_fmt.py - raw worker shards -> final fmt_follow / concise_reason slices.

usage: finalize_fmt.py --raw /opt/fd1t/synth/_work/raw --decon /opt/fd1t/synth/_work/decon_scan --out /opt/fd1t/synth [--val 2000]
  1. exact question dedup across workers and slices (qf.h64), first occurrence kept;
  2. near-duplicate questions: MinHash LSH on the per-record question signatures (16 bands x 4), pairs confirmed at >= 80% agreement;
  3. flagship 13-gram decontamination masks from decontam.py scan (master_index13), when present for a shard;
  4. independent re-verification of every assistant turn (fmt_parse.check + budget_check + clean end + repetition) - must pass;
  5. held-out validation split (chat records, ~VAL per slice, chosen by question hash) -> <slice>/heldout/, excluded from training;
  6. writes <slice>/part-NNNN.jsonl.zst + .fdone, MANIFEST.json, STATS.json.
"""
import fmt_env  # noqa: F401
import argparse, collections, glob, io, json, os, re
import numpy as np
import zstandard as zstd
from fmt_parse import check, budget_check
from fmt_sample import rep_reason

SLICES = ("fmt_follow", "concise_reason")
H64 = re.compile(r'"qf": \{"h64": "([0-9a-f]{16})"\}')


def lines(p):
    with open(p, "rb") as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")


def shards(raw):
    return [(s, p) for s in SLICES for p in sorted(glob.glob(f"{raw}/{s}/w*.jsonl.zst"))]


def near_dup(sigs, thr=0.8):
    n = len(sigs); drop = np.zeros(n, bool)
    for b in range(16):
        k = sigs[:, 4 * b:4 * b + 4].astype(np.uint64)
        key = (k[:, 0] << np.uint64(32) | k[:, 1]) ^ ((k[:, 2] << np.uint64(32) | k[:, 3]) * np.uint64(0x9E3779B97F4A7C15))
        o = np.argsort(key, kind="stable"); ks = key[o]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ends = np.r_[starts[1:], n]
        for a, e in zip(starts[ends - starts > 1], ends[ends - starts > 1]):
            grp = np.sort(o[a:e]); lead = grp[0]
            agree = (sigs[grp[1:]] == sigs[lead]).mean(axis=1)
            drop[grp[1:][agree >= thr]] = True
    return drop


CNK12_TAIL = re.compile(r"(?i)this (question|problem) (mainly )?(tests|examines|assesses)|the key to (solving )?this (problem|question)|is a basic question|is a medium(-level)? question")
FLOAT_JUNK = re.compile(r"\d\.\d{6,}")
MC_GOLD = re.compile(r"\\text\{\s*\(?[A-E]\)|^\(?[A-E]\)\s|^\(?[A-E]\)$")


def content_filter(r, shard):
    """drops found by the read-audit (see FMT_CONCISE_SLICES_zh.md section 8)"""
    m = r["meta"]
    if m["item_src"] == "gsm8k_train" and not os.path.basename(shard).startswith("w9"):
        return "gsm8k_unpunctuated_steps_rebuilt_in_patch"
    if any(ck["gold"].get("atype") == "math" and MC_GOLD.search(str(ck["gold"].get("gold", ""))) for ck in m["checks"]):
        return "math_gold_is_option_label"
    if m["item_src"] == "numina15" and CNK12_TAIL.search(r["text"]):
        return "numina_exam_commentary"
    if m.get("multi") == "reformat" and m["checks"][-1]["spec"].get("json_reason"):
        return "reformat_turn_with_reasoning"
    if m["item_src"] == "numina15" and FLOAT_JUNK.search(r["text"]):
        return "numina_float_garbage"            # orca-math style inverted problems ("27.428571428571427 inches")
    if any("\\$" in str(ck["gold"].get("gold", "")) for ck in m["checks"]):
        return "escaped_dollar_gold"
    if m["task"] == "puzzle.zebra" and msgs_first_reply(r, m) and ZEBRA_WEAK.match(msgs_first_reply(r, m)):
        return "zebra_derivation_starts_with_elimination"
    return ""


ZEBRA_WEAK = re.compile(r"(\d+\. )?(No one else can fill|Only one option remains|By elimination|排除其他可能|该位置只剩)")
LONE_THEREFORE = re.compile(r"^Therefore, (\$\\boxed\{.*\}\$\.)$", re.S)


def msgs_first_reply(r, m):
    msgs = m.get("messages")
    if msgs:
        return next((x["content"] for x in msgs if x["role"] == "assistant"), "")
    return r["text"][-m["reply_len"]:] if m.get("reply_len") else ""


def repair_lone_therefore(r):
    """an answer-only reply 'Therefore, $\\boxed{X}$.' with nothing before it reads oddly: make it 'The answer is $\\boxed{X}$.'"""
    m = r["meta"]; changed = False
    msgs = m.get("messages")
    if msgs:
        for x in msgs:
            if x["role"] == "assistant" and LONE_THEREFORE.match(x["content"]):
                new = LONE_THEREFORE.sub(r"The answer is \1", x["content"])
                r["text"] = r["text"].replace("[assistant]\n" + x["content"], "[assistant]\n" + new); x["content"] = new; changed = True
    elif m.get("reply_len"):
        rep = r["text"][-m["reply_len"]:]
        if LONE_THEREFORE.match(rep):
            new = LONE_THEREFORE.sub(r"The answer is \1", rep)
            r["text"] = r["text"][:-m["reply_len"]] + new; m["reply_len"] = len(new); changed = True
    return changed


ZH_BARE = re.compile(r"((?:答案|结果|答|最终答案|【答案】)：(?:X|<答案>))(?=[\u4e00-\u9fff（])")


def repair_zh_clause(r):
    """zh templates that end with a bare pattern ("结果：X") had the next clause glued on ("结果：X数字后写上单位"): put it on a new line"""
    if r["lang"] != "zh":
        return False
    msgs = r["meta"].get("messages")
    changed = False
    if msgs:
        for x in msgs:
            if x["role"] != "assistant" and ZH_BARE.search(x["content"]):
                x["content"] = ZH_BARE.sub(r"\1\n", x["content"]); changed = True
    if ZH_BARE.search(r["text"]):
        r["text"] = ZH_BARE.sub(r"\1\n", r["text"]); changed = True
    return changed


def reverify(r):
    m = r["meta"]; msgs = m.get("messages")
    replies = [x["content"] for x in msgs if x["role"] == "assistant"] if msgs else [r["text"][-m["reply_len"]:]]   # plain: reply = text tail
    for rep, ck in zip(replies, m["checks"]):
        it = dict(ck["gold"]); it.setdefault("lang", r["lang"])
        why = check(rep, it, ck["spec"]) or budget_check(rep, ck["spec"]) or rep_reason(rep)
        if why: return why
    return ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--decon", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--val", type=int, default=2000); a = ap.parse_args()
    sh = shards(a.raw); st = collections.Counter()
    # ---- pass 1: hashes + signatures
    h, sigs, owner, pre = [], [], [], []
    for si, (s, p) in enumerate(sh):
        hs = []
        for l in lines(p):
            hs.append(H64.search(l).group(1))
            pre.append('"item_src": "gsm8k_train"' in l and not os.path.basename(p).startswith("w9"))   # superseded by the patch run
        sg = np.load(p[:-10] + ".qsig.npy"); assert len(sg) == len(hs), p
        h += hs; sigs.append(sg); owner.append(np.full(len(hs), si, np.int32))
    sigs = np.concatenate(sigs); n = len(h); print("records", n, flush=True)
    hv = np.array([int(x, 16) for x in h], np.uint64); pre = np.array(pre, bool)
    hd = hv.copy(); hd[pre] = np.arange(pre.sum(), dtype=np.uint64) + np.uint64(1)   # superseded records never win the dedup
    _, first = np.unique(hd, return_index=True); exact = np.ones(n, bool); exact[first] = False; exact[pre] = False
    sigs[pre] = np.arange(pre.sum() * 64, dtype=np.uint64).reshape(-1, 64).astype(np.uint32) if pre.any() else sigs[pre]
    nd = near_dup(sigs) & ~exact
    st["drop_exact_dup"] = int(exact.sum()); st["drop_near_dup"] = int(nd.sum())
    keep = ~(exact | nd)
    # ---- validation selection: chat records, lowest question hashes per slice
    sl_of = np.array([SLICES.index(sh[o][0]) for o in np.concatenate(owner)], np.int8)
    # ---- pass 2: decon masks, re-verify, write
    W = {}; val = {s: [] for s in SLICES}; man = {s: collections.Counter() for s in SLICES}
    lens = {s: collections.defaultdict(list) for s in SLICES}; fam = {s: collections.Counter() for s in SLICES}
    tasks = {s: collections.Counter() for s in SLICES}; tmpl = {s: collections.Counter() for s in SLICES}; src = {s: collections.Counter() for s in SLICES}
    cand_val = {s: set(np.sort(hv[keep & (sl_of == i)])[: a.val * 3].tolist()) for i, s in enumerate(SLICES)}
    for s in SLICES:
        os.makedirs(f"{a.out}/{s}/heldout", exist_ok=True)
        W[s] = dict(part=0, n=0, w=None, fh=None)

    def wopen(s):
        d = W[s]; d["path"] = f"{a.out}/{s}/part-{d['part']:04d}.jsonl.zst"; d["fh"] = open(d["path"] + ".tmp", "wb")
        d["w"] = zstd.ZstdCompressor(level=6).stream_writer(d["fh"]); d["n"] = 0

    def wclose(s):
        d = W[s]
        if d["w"] is None: return
        d["w"].close(); d["fh"].close(); os.replace(d["path"] + ".tmp", d["path"]); open(d["path"] + ".fdone", "w").write("ok\n")
        d["part"] += 1; d["w"] = None

    gi = 0
    for si, (s, p) in enumerate(sh):
        dm = f"{a.decon}/synth__{s}__{os.path.basename(p).replace('w', 'part-w', 1)}.npz" if a.decon else ""
        dk = np.load(dm)["keep"] if dm and os.path.exists(dm) else None
        if a.decon and dk is None: st["shards_without_decon_mask"] += 1
        for j, l in enumerate(lines(p)):
            g = gi; gi += 1
            if not keep[g]: continue
            if dk is not None and not dk[j]:
                st[f"drop_master13_decon:{s}"] += 1; continue
            r = json.loads(l); m = r["meta"]
            why = content_filter(r, p)
            if why:
                st[f"drop_audit:{s}:{why}"] += 1; continue
            why = reverify(r)
            if why:
                st[f"drop_reverify:{s}:{why}"] += 1; continue
            if m["variant"] == "chat" and int(hv[g]) in cand_val[s] and len(val[s]) < a.val:
                val[s].append(r); continue
            if repair_zh_clause(r):
                st[f"repaired_zh_clause:{s}"] += 1; l = json.dumps(r, ensure_ascii=False) + "\n"
            if repair_lone_therefore(r):
                st[f"repaired_lone_therefore:{s}"] += 1; l = json.dumps(r, ensure_ascii=False) + "\n"
            d = W[s]
            if d["w"] is None: wopen(s)
            d["w"].write(l.encode() if l.endswith("\n") else (l + "\n").encode()); d["n"] += 1
            if d["n"] >= 100000: wclose(s)
            mc = man[s]; mc["docs"] += 1; mc["tokens"] += m["n_tok"]; mc["reply_tokens"] += m["n_tok_reply"]
            mc[f"tokens:{r['lang']}"] += m["n_tok"]; mc[f"docs:{r['lang']}"] += 1; mc[f"tokens:{'gen' if m['gen'] else 'hf'}"] += m["n_tok"]
            mc[f"variant:{m['variant']}"] += 1; mc[f"turns:{m['turns']}"] += 1
            if m.get("budget"): mc[f"budget:{m['budget']}"] += 1
            fam[s][m["fam"]] += 1; tasks[s][f"{m['task']}|{r['lang']}"] += 1; src[s][m["item_src"]] += m["n_tok"]
            for t in m["tmpl"]: tmpl[s][t] += 1
            if len(lens[s][r["lang"]]) < 400000:
                lens[s][r["lang"]].append((m["n_tok"], m["n_tok_reply"]))
    for s in SLICES:
        wclose(s)
        with open(f"{a.out}/{s}/heldout/val.jsonl", "w") as f:
            for r in val[s]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = {}
    for s in SLICES:
        L = {lg: np.array(v) for lg, v in lens[s].items()}
        pct = {lg: dict(total=np.percentile(x[:, 0], [10, 50, 90, 99]).round().tolist(), reply=np.percentile(x[:, 1], [10, 50, 90, 99]).round().tolist(),
                        reply_max=int(x[:, 1].max())) for lg, x in L.items() if len(x)}
        fam_tm = collections.defaultdict(collections.Counter)
        for t, c in tmpl[s].items(): fam_tm[t.split(":")[0]][t] += c
        top = {f: dict(n_templates=len(c), top_share=round(max(c.values()) / sum(c.values()), 4)) for f, c in fam_tm.items()}
        allt = sum(tmpl[s].values())
        out[s] = dict(manifest=man[s], families=fam[s], template_top=top, overall_top_template_share=round(max(tmpl[s].values()) / allt, 4) if allt else 0,
                      lengths=pct, tasks=tasks[s], source_tokens=src[s], val=len(val[s]))
    json.dump(dict(finalize=st, slices=out), open(f"{a.out}/fmt_slices_STATS.json", "w"), indent=1, ensure_ascii=False)
    for s in SLICES:
        json.dump(dict(slice=s, docs=man[s]["docs"], tokens=man[s]["tokens"], parts=W[s]["part"], val_docs=len(val[s]), record="flagship clean-shard format "
                       "(chat: meta.messages -> EOT role ... END; plain: text)", group="synth", built="2026-12-01"),
                  open(f"{a.out}/{s}/MANIFEST.json", "w"), indent=1)
    print(json.dumps(st), {s: dict(man[s]) for s in SLICES}, flush=True)


if __name__ == "__main__":
    main()
