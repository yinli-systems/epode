"""EleutherAI/proof-pile-2 algebraic-stack/train/<file>.jsonl.zst (formal / CAS languages only) -> norm/math/algstack_formal. usage: <relpath>
Selection: formal/CAS files only (agda coq isabelle lean idris gap maple haskell); 300..400000 chars; repo 'mathlib3port' dropped (mathport auto-translation with #align noise);
proofsteps goal-state dumps NOT taken (machine dumps, rubric D)."""
import os, sys, json, io, re
import zstandard as zstd
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
rel = sys.argv[1]; fn = os.path.basename(rel).replace(".jsonl.zst", "")
LANG = {"agda": "agda", "github-coq-train": "coq", "github-isabelle-train": "isabelle", "github-lean-train": "lean", "idris": "idris", "gap": "gap", "maple": "maple", "haskell": "haskell"}
lang = next(v for k, v in LANG.items() if fn.startswith(k)); tag = fn
OUT = "/opt/pretrain_next/data500b/norm/math/algstack_formal"; RAW = "/opt/pretrain_next/data500b/raw/math/algstack"
SEL = "algebraic-stack formal/CAS languages; 300..400000 chars; repos mathlib3port / Mathlib4_auto (auto-ported, `sorry` placeholders) and any file with >=3 `sorry` dropped; no proofstep dumps; Hets-generated Isabelle (Header.initialize/record), fiat-crypto generated Coq (Crypto.Specific), mean line length > 200 rejected; haskell not taken (not mathematics)"
if ShardWriter.is_done(OUT, tag): sys.exit(0)
for a in range(4):
    try: p = hf_hub_download("EleutherAI/proof-pile-2", rel, repo_type="dataset", local_dir=RAW); break
    except Exception as e: print("retry", a, e, flush=True)
w = ShardWriter(OUT, "algstack_formal", "math", "per-repository licences (not altered by Proof-Pile-2); see meta.repo", "EleutherAI/proof-pile-2", "algebraic-stack", "901a9273a770e9d4138c5ddd91802f9c5c6cdc4b", SEL, tag)
n = 0
rd = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")
for l in rd:
    r = json.loads(l); n += 1; t = r["text"]; m = r["meta"]
    if isinstance(m, str): m = json.loads(m)
    if len(t) < 300 or len(t) > 400000 or m.get("repo") in ("mathlib3port", "Mathlib4_auto") or t.count("sorry") >= 3: w.reject(); continue
    if "Header.initialize" in t or "Header.record" in t or "Require Import Crypto.Specific." in t or len(t) / (t.count("\n") + 1) > 200: w.reject(); continue  # Hets-generated Isabelle, fiat-crypto generated Coq, minified
    meta = dict(domain="math", kind="formal", repo=m.get("repo"), author=m.get("author"), path=(m.get("path") or "").split("/", 3)[-1], sha=m.get("sha"), n_chars=len(t))
    w.add(t, "code:" + lang, orig_id=None, url=None, meta=meta)
print(tag, "in", n, w.close(), flush=True); os.remove(p)
