"""Adapter: bigcode/commitpackft (mit, per-commit licence kept). text = commit message + unified diff of one file (old->new contents).
Selection: permissive licence only (mit/bsd*/apache/isc/unlicense/cc0/zlib); mainstream languages; message >=3 words, not Merge/Revert/auto-title; diff 500..24000 chars; >= 4 added lines; message >=5 words after stripping review/trailer lines; markdown commits skipped; code_filters on new contents (generated/minified/vendor)."""
import os, sys, json, re, collections, difflib, hashlib
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from huggingface_hub import hf_hub_download
from normlib import ShardWriter
from code_filters import keep_file
LANGS = "c# python javascript typescript java c c++ go rust ruby php shell kotlin scala swift sql lua haskell julia r dart clojure elixir erlang ocaml perl powershell cmake dockerfile markdown yaml json".split()
SKIP_LANG = {"yaml", "json", "markdown"}
LICOK = {"mit", "bsd-3-clause", "bsd-2-clause", "apache-2.0", "isc", "unlicense", "cc0-1.0", "zlib", "bsd-3-clause-clear"}
OUT = "/opt/pretrain_next/data500b/norm/code/commitpackft"; RAW = "/opt/pretrain_next/data500b/raw/code/commitpackft"
BADMSG = re.compile(r"^(merge|revert|bump|update (readme|version)|initial commit|wip|fix typo\W*$|\W*$)", re.I)
def run(lang):
    tag = lang.replace("+", "p").replace("#", "s")
    if ShardWriter.is_done(OUT, tag): return
    try: p = hf_hub_download("bigcode/commitpackft", f"data/{lang}/data.jsonl", repo_type="dataset", local_dir=RAW)
    except Exception as e: print("skip", lang, str(e)[:80]); return
    w = ShardWriter(OUT, "commitpackft", "code", "permissive per commit (meta.license)", "bigcode/commitpackft", lang, "", __doc__.split("Selection:")[1].strip(), tag)
    st = collections.Counter()
    for l in open(p):
        d = json.loads(l)
        msg = "\n".join(x for x in (d["message"] or "").split("\n") if not re.match(r"(git-svn-id|Review URL|Cr-Commit-Position|Signed-off-by|Change-Id|Reviewed-on|Differential Revision|Reviewed-by|Co-authored-by|BUG=|TEST=|R=)", x.strip(), re.I)).strip()
        if d["license"] not in LICOK: st["license"] += 1; continue
        if len(msg.split()) < 5 or BADMSG.match(msg) or len(msg) > 4000: st["message"] += 1; continue
        path = d["new_file"]; ok, why = keep_file(d["new_contents"], path, "", min_chars=40, max_chars=200_000)
        if not ok: st[why] += 1; continue
        diff = "".join(difflib.unified_diff(d["old_contents"].splitlines(True), d["new_contents"].splitlines(True), f"a/{d['old_file']}", f"b/{path}", n=3))
        added = sum(1 for x in diff.split("\n") if x.startswith("+") and not x.startswith("+++"))
        if not (500 <= len(diff) <= 24000) or added < 4: st["diff_size"] += 1; continue
        if not diff.endswith("\n"): diff += "\n\\ No newline at end of file\n"
        text = f"Commit message:\n{msg}\n\nChange to {path}:\n\n```diff\n{diff}```\n"
        w.add(text, "code:" + d["lang"].lower() if False else "en", orig_id=d["commit"] + ":" + path, meta=dict(repos=d["repos"].split(",")[0] if d["repos"] else None, repo=(d["repos"] or "").split(",")[0], path=path, language=d["lang"], license=d["license"], commit=d["commit"], kind="commit_diff"))
    w.reject(sum(st.values())); w.close(); os.remove(p); print("done", lang, w.stats["docs"], dict(st), flush=True)
if __name__ == "__main__":
    for l in LANGS:
        if l not in SKIP_LANG: run(l)
