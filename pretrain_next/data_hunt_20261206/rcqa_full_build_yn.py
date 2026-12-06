#!/usr/bin/env python3
"""rcqa_full_build.py (FLAGSHIP pod, nice 19 + ionice idle, 4 worker processes; 2026-12-06 05:30 Dubai

Full build of the only candidate that passed the manual audit (A+B 96% / D 0%) and has the highest learnable gap (0.70 bit/token vs Saga):
allenai/dolma3_dolmino_pool wiki_to_rcqa (Wikipedia passage + extractive question + answer, ODC-By).
Output goes to a STAGING directory only (/opt/fd1t/staging/wiki_qa_c000), never into reels_s1: it enters training only after the proxy A/B,
the official gates (decon_v2 scan, junk refine, heldout keys, compaction, chunk_qa) and an explicit OK on a new --mix.
Per doc: plain text (no chat tokens) "Passage: ...\\n\\nQuestion: ...\\nAnswer: ..."; stray <code>/</code> lines removed; passage >= 150 chars;
non-empty answer; answers longer than 300 chars dropped (extractive QA should be short); exact-duplicate texts dropped (md5).
Packing like build_reels.py: [EOT] + tokens per doc, docs in a fixed hashed order, part-NNNN.u16 of ~1 Gtok; CHUNK.json in the same schema."""
import collections, hashlib, json, os, re, subprocess, sys, time, urllib.request
import multiprocessing as mp
import numpy as np
DS = "allenai/dolma3_dolmino_pool"; HF = "https://huggingface.co"; EOT = 0
O = os.environ.get("OUTDIR", "/opt/fd1t/staging/wiki_qa_yn_c000"); TMP = O + "/_tmp"; os.makedirs(TMP, exist_ok=True)
PARTTOK = 1_000_000_000
T = None
RX = re.compile(r"(?s)Passage:\s*(.*?)\n\s*\nQuestion:\s*(.+?)\nAnswer:\s*(.+)$")


def tok():
    global T
    if T is None:
        from tokenizers import Tokenizer
        T = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json")
    return T


def list_files(folder):
    out, url = [], f"{HF}/api/datasets/{DS}/tree/main/{folder}?recursive=true"
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "data-lane"}), timeout=120) as r:
            out += [x["path"] for x in json.load(r) if x.get("type") == "file" and x["path"].endswith(".jsonl.zst")]
            nxt = [p.split(";")[0].strip("<> ") for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
        url = nxt[0] if nxt else None
    return out


def work(a):
    i, f = a
    out = f"{TMP}/{i:05d}.npz"
    if os.path.exists(out): return i, None
    c = collections.Counter()
    for t_ in range(4):
        p = subprocess.run(f"curl -sL --fail --max-time 600 '{HF}/datasets/{DS}/resolve/main/{f}' | zstd -dc", shell=True, capture_output=True, text=True)
        if p.returncode == 0 and p.stdout: break
        time.sleep(10 + 20 * t_)
    else:
        return i, {"download_fail": 1}
    ids, lens, md5s, pool = [], [], [], []
    for l in p.stdout.splitlines():
        try: t = json.loads(l).get("text") or ""
        except Exception: c["bad_json"] += 1; continue
        c["read"] += 1
        t = "\n".join(x for x in t.split("\n") if x.strip() not in ("</code>", "<code>")).strip()
        m = RX.match(t)
        if not m: c["no_format"] += 1; continue
        if len(m.group(1)) < 150: c["short_passage"] += 1; continue
        ans = m.group(3).strip()
        if not ans: c["empty_answer"] += 1; continue
        if len(ans) > 300: c["long_answer"] += 1; continue
        # 12-06 06:25: 4 templates by hash (proxy: one fixed "Passage/Question/Answer" template dropped BoolQ 57.7 -> 38.0)
        p_, q_, a_ = m.group(1).strip(), m.group(2).strip(), ans
        hh = lambda k: int(hashlib.sha256((k + "|" + t).encode()).hexdigest()[:8], 16)
        r_ = hh("tpl") % 100
        # 12-06 07:40: 32% Passage/Question/Answer, 12% Q:/A:, 12% unlabeled, 12% statement, 32% yes/no verification balanced 50/50
        # (proxy: span-only answers flipped the yes/no prior, BoolQ 57.7 -> 38-41; wrong answers come from other docs of the same file)
        if r_ < 32: c["tpl_orig"] += 1
        elif r_ < 44: t = f"{p_}\n\nQ: {q_}\nA: {a_}"; c["tpl_qa"] += 1
        elif r_ < 56: t = f"{p_}\n\n{q_}\n{a_}"; c["tpl_plain"] += 1
        elif r_ < 68: t = f"{p_}\n\nIn the passage above, the answer to the question \"{q_}\" is: {a_}"; c["tpl_stmt"] += 1
        else:
            wrong = pool[hh("w") % len(pool)] if pool else None
            if wrong is None or wrong.lower() == a_.lower() or hh("yn") % 2 == 0:
                t = f"{p_}\n\nQuestion: {q_} Is the answer \"{a_}\"?\nAnswer: Yes, the answer is {a_}."; c["yn_yes"] += 1
            else:
                t = f"{p_}\n\nQuestion: {q_} Is the answer \"{wrong}\"?\nAnswer: No, according to the passage the answer is {a_}."; c["yn_no"] += 1
        pool.append(a_); del pool[:-2000]
        e = tok().encode(t, add_special_tokens=False).ids
        if not e or min(e) < 32: c["special_id"] += 1; continue
        ids.append(np.array([EOT] + e, dtype=np.uint16)); lens.append(len(e) + 1)
        md5s.append(hashlib.md5(t.encode()).hexdigest()[:16]); c["kept"] += 1
    np.savez(out + ".tmp.npz", tokens=np.concatenate(ids) if ids else np.zeros(0, np.uint16), lens=np.array(lens, np.int64), md5=np.array(md5s))
    os.replace(out + ".tmp.npz", out)
    return i, dict(c)


if __name__ == "__main__":
    t0 = time.time()
    files = sorted(sum((list_files(f"data/wiki_to_rcqa-part{k}") for k in (1, 2, 3)), []))
    print("files", len(files), flush=True)
    tot = collections.Counter()
    with mp.Pool(int(os.environ.get("PROCS", "4"))) as pool:
        for n, (i, c) in enumerate(pool.imap_unordered(work, list(enumerate(files)), chunksize=4)):
            if c: tot.update(c)
            if n % 500 == 0: print(f"{time.time() - t0:7.0f}s {n}/{len(files)} {dict(tot)}", flush=True)
    # merge: exact dedup across files, hashed order, ~1 Gtok parts
    docs = []; seen = set(); dup = 0
    for i in range(len(files)):
        z = np.load(f"{TMP}/{i:05d}.npz"); off = np.concatenate([[0], np.cumsum(z["lens"])])
        for k, h in enumerate(z["md5"]):
            if h in seen: dup += 1; continue
            seen.add(h); docs.append((int(hashlib.sha256(f"wiki_qa|{h}".encode()).hexdigest()[:12], 16), i, int(off[k]), int(off[k + 1])))
    docs.sort()
    part, cur, ntok, parts = 0, [], 0, []
    cache = {i: np.load(f"{TMP}/{i:05d}.npz")["tokens"] for i in range(len(files))}   # all tokens in RAM (~6 GB), no random file reads
    def flush():
        global part, cur
        if not cur: return
        a = np.concatenate(cur); fn = f"{O}/part-{part:04d}.u16"; a.tofile(fn + ".tmp"); os.replace(fn + ".tmp", fn)
        parts.append((fn, int(len(a)))); part += 1; cur = []
    curtok = 0
    for _, i, s, e in docs:
        x = cache[i][s:e]; cur.append(x); curtok += len(x); ntok += len(x)
        if curtok >= PARTTOK: flush(); curtok = 0
    flush()
    tot["exact_dup"] = dup
    card = {"group": "wiki_qa", "chunk": os.path.basename(O), "parts": len(parts),
            "stats": {"docs": int(tot["read"]), "kept": len(docs), "dup": dup, "low": 0, "rule": 0, "val": 0, "reject": 0, "para_dup": 0,
                      "para_chars_removed": 0, "tokens": int(ntok)},
            "tokens_by_source": {"dolmino_wiki_rcqa": int(ntok)},
            "cuts": {"dolmino_wiki_rcqa": {"group": "en_ref", "domain": "wiki_qa", "top": None, "synthetic": True,
                     "gate": "2026-12-06: allenai/dolma3_dolmino_pool wiki_to_rcqa (ODC-By); manual audit 25 docs "
                             "A+B 96% / D 0%; learnable gap 0.70 bit/tok vs Saga (highest of 34 sources); plain text only; exact dedup; "
                             "official gates (decon_v2 + junk + heldout keys + compaction + chunk_qa) before any mix use; paragraph Bloom NOT applied "
                             "(passages repeat FineWiki paragraphs on purpose: same knowledge in question form); templates by hash: 32% Passage/Question/Answer, 12% Q:/A:, 12% unlabeled, 12% statement, 32% yes/no verification (50/50)"}},
            "filter_counts": dict(tot), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builder": "data_hunt_20261206/rcqa_full_build.py"}
    json.dump(card, open(f"{O}/CHUNK.json", "w"), indent=1)
    print("WIKI_QA_BUILD_DONE", len(docs), "docs", ntok, "tokens", len(parts), "parts", round(time.time() - t0), "s", flush=True)
