#!/usr/bin/env python3
"""sample_hunt.py OUT_DIR [N].
Random sample of every new candidate in data_hunt_20261206/README_zh.md, without downloading the datasets:
  rows  - HF datasets-server /rows API: 12 random offsets x 100 rows over the whole split (same as synth_research sample_rows.py)
  file  - 4 files spread over the folder: parquet = one random row group via HTTP range reads (HfFileSystem);
          jsonl.zst = stream the head of the file (curl | zstd -dc | head), keep a random subset.
Output OUT_DIR/<name>.jsonl, one {name, sub, text, src, meta} per row (synth_score.py format). Anonymous access (all public)."""
import json, os, random, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
O = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 1200; os.makedirs(O, exist_ok=True); rnd = random.Random(1206)
API = "https://datasets-server.huggingface.co/rows?"; HF = "https://huggingface.co"


def synth(r):   # SYNTH: user query + final answer (the reasoning trace uses Pleias' own notation; scored separately as synth_en_reason)
    return (r.get("query") or "").strip() + "\n\n" + (r.get("synthetic_answer") or "").strip()


def synth_reason(r):
    return (r.get("query") or "").strip() + "\n\n" + (r.get("synthetic_reasoning") or "").strip() + "\n\n" + (r.get("synthetic_answer") or "").strip()


def col(c):
    return lambda r: r.get(c) or ""


# (name, kind, dataset, config/folder, split, text builder, keep filter, meta keys)
C = [("synth_en", "rows", "PleIAs/SYNTH", "default", "train", synth, lambda r: r.get("language") == "en", ["exercise", "query_seed_url"]),
     ("synth_en_reason", "rows", "PleIAs/SYNTH", "default", "train", synth_reason, lambda r: r.get("language") == "en", ["exercise"]),
     ("ufw_l3_en_qa", "rows", "openbmb/Ultra-FineWeb-L3", "Ultra-FineWeb-L3-en-QA-Synthetic", "train", col("content"), None, ["style"]),
     ("ufw_l3_zh_qa", "rows", "openbmb/Ultra-FineWeb-L3", "Ultra-FineWeb-L3-zh-QA-Synthetic", "train", col("content"), None, ["style"]),
     ("udm_l3_qa", "rows", "openbmb/UltraData-Math", "UltraData-Math-L3-QA-Synthetic", "train", col("content"), None, []),
     ("udm_l3_textbook", "rows", "openbmb/UltraData-Math", "UltraData-Math-L3-Textbook-Exercise-Synthetic", "train", col("content"), None, []),
     ("udm_l3_multistyle", "rows", "openbmb/UltraData-Math", "UltraData-Math-L3-Multi-Style-Synthetic", "train", col("content"), None, []),
     ("udm_l3_conv", "rows", "openbmb/UltraData-Math", "UltraData-Math-L3-Conversation-Synthetic", "train", col("content"), None, []),
     ("megamath_promax", "rows", "OctoThinker/MegaMath-Web-Pro-Max", "default", "train", col("text"), None, ["domain", "url"]),
     ("calc_qa", "rows", "open-alchemy/code-alchemy", "code-qa", "train", col("text"), None, ["corpus", "style", "language"]),
     ("dolmino_cranemath", "rows", "allenai/dolma3_dolmino_pool", "cranemath", "train", col("text"), None, []),
     ("dolmino_cranecode", "rows", "allenai/dolma3_dolmino_pool", "cranecode", "train", col("text"), None, []),
     ("dolmino_megamatt", "rows", "allenai/dolma3_dolmino_pool", "megamatt", "train", col("text"), None, []),
     ("dolmino_olmocr_sci", "rows", "allenai/dolma3_dolmino_pool", "olmocr_science_pdfs", "train", col("text"), None, []),
     ("biomed_edu3", "rows", "almanach/Biomed-Enriched", "default", "commercial", col("text"),
      lambda r: (r.get("educational_score") or 0) >= 3, ["document_type", "educational_score", "section_title"]),
     ("legal_ecfr_qa", "rows", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-eCFR-QA", "train", col("text"), None, []),
     ("legal_caselaw_sum", "rows", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-Case-Law-Summary", "train", col("text"), None, []),
     ("calc_qa_f", "file", "open-alchemy/code-alchemy", "code-qa", None, col("text"), None, ["language"]),   # rows API 422 -> file read
     ("calc_enhance", "file", "open-alchemy/code-alchemy", "code-enhance", None, col("text"), None, ["language"]),
     ("eai_stem", "file", "EssentialAI/eai-taxonomy-stem-w-dclm", "", None, col("text"), None, []),
     ("eai_med", "file", "EssentialAI/eai-taxonomy-med-w-dclm", "", None, col("text"), None, []),
     ("dolmino_wiki_rcqa", "file", "allenai/dolma3_dolmino_pool", "data/wiki_to_rcqa-part1", None, col("text"), None, []),
     ("dolmino_reddit_flash", "file", "allenai/dolma3_dolmino_pool", "data/reddit_to_flashcards", None, col("text"), None, []),
     ("dolmino_nemo_synthqa", "file", "allenai/dolma3_dolmino_pool", "data/nemotron-synth-qa", None, col("text"), None, []),
     ("dolmino_stemcrawl", "file", "allenai/dolma3_dolmino_pool", "data/stem-heavy-crawl", None, col("text"), None, [])]
only = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None


def get(url, tries=6):
    err = None
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "data-hunt-sampler"}), timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:     # 12-06: 4xx (e.g. 422 = response too large) is permanent -> fail fast
            err = e
            if 400 <= e.code < 500 and e.code != 429: break
            time.sleep(5 + 10 * t)
        except Exception as e:
            err = e; time.sleep(5 + 10 * t)
    raise err


def rows_api(ds, cfg, split, off, ln):
    return get(API + urllib.parse.urlencode(dict(dataset=ds, config=cfg, split=split, offset=off, length=ln)))


def list_files(ds, folder):
    out, url = [], f"{HF}/api/datasets/{ds}/tree/main/{folder}".rstrip("/") + "?recursive=true&expand=false"
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "data-hunt-sampler"}), timeout=120) as r:
            out += [x for x in json.load(r) if x.get("type") == "file"]
            nxt = [p.split(";")[0].strip("<> ") for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
        url = nxt[0] if nxt else None
        if len(out) > 20000: break
    return [x["path"] for x in out if x["path"].endswith((".parquet", ".jsonl.zst", ".jsonl.gz", ".jsonl"))]


def file_rows(ds, path, k):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        with HfFileSystem().open(f"datasets/{ds}/{path}", "rb", block_size=8 << 20) as fh:
            pf = pq.ParquetFile(fh); g = rnd.randrange(pf.metadata.num_row_groups)
            names = pf.schema_arrow.names; cols = [c for c in names if c in ("text", "content", "language", "lang")] or names[:3]
            t = pf.read_row_group(g, columns=cols).to_pylist()
        return rnd.sample(t, min(k, len(t)))
    url = f"{HF}/datasets/{ds}/resolve/main/{path}"
    dec = "zstd -dc" if path.endswith(".zst") else ("gzip -dc" if path.endswith(".gz") else "cat")
    p = subprocess.run(f"curl -sL --max-time 300 '{url}' | {dec} 2>/dev/null | head -n {k * 8}", shell=True, capture_output=True, text=True)
    t = []
    for l in p.stdout.splitlines():
        if l.startswith("{"):
            try: t.append(json.loads(l))
            except Exception: pass            # 12-06: the last line of a head-cut stream can be truncated
    return rnd.sample(t, min(k, len(t)))


for name, kind, ds, cfg, split, build, keep, mk in C:
    if only and name not in only: continue
    out = f"{O}/{name}.jsonl"
    if os.path.exists(out) and sum(1 for _ in open(out)) >= N * 0.5: print("have", name, flush=True); continue
    rows, t0 = [], time.time()
    try:
        if kind == "rows":
            tot = rows_api(ds, cfg, split, 0, 1)["num_rows_total"]
            nofs = (N + 99) // 100 * (4 if keep and name == "biomed_edu3" else 1)
            for off in sorted(rnd.randrange(0, max(1, tot - 100)) for _ in range(nofs)):
                d = None
                for ln in (100, 20, 5):              # 12-06: big rows -> 422 at 100; retry the same offset with fewer rows
                    try:
                        d = rows_api(ds, cfg, split, off, ln); break
                    except Exception as e:
                        print("FAIL rows", name, off, ln, repr(e)[:120], flush=True)
                if d is None: continue
                for x in d["rows"]:
                    r = x["row"]
                    if keep and not keep(r): continue
                    rows.append(dict(name=name, sub=cfg, text=build(r), src=None, meta={k: r.get(k) for k in mk}))
                time.sleep(0.5)
            rows = rows[:N]; info = f"of {tot}"
        else:
            fs = list_files(ds, cfg)
            if name == "dolmino_stemcrawl": fs = [f for f in fs if "science_math_and_technology" in f] or fs
            if name == "eai_stem" or name == "eai_med": fs = [f for f in fs if f.endswith(".parquet")]
            pick = [fs[int(len(fs) * q)] for q in (0.12, 0.37, 0.62, 0.87)] if len(fs) >= 4 else fs
            for f in pick:
                for r in file_rows(ds, f, N // len(pick)):
                    rows.append(dict(name=name, sub=f, text=build(r), src=None, meta={k: r.get(k) for k in mk}))
            info = f"from {len(pick)} of {len(fs)} files"
    except Exception as e:
        print("FAIL", name, repr(e)[:300], flush=True); continue
    rows = [r for r in rows if isinstance(r["text"], str) and r["text"].strip()]
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("SAMPLED", name, len(rows), info, round(time.time() - t0), "s", flush=True)
print("SAMPLE_HUNT_DONE", flush=True)
