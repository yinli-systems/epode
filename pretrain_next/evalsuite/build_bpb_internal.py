#!/usr/bin/env python3
"""build_bpb_internal.py - internal BPB tasks.
Source: valsuite suite_v1 LM slices (built 2026-11-28, held-out docs; all 19 slices' 13-grams are in master_index13, so the
flagship training data is deconned against them by construction).
Writes /opt/evalsuite/full/bpb_<x>.jsonl and subset/bpb_<x>.jsonl (subset == full: every set is small, BPB has low variance)
and merges the entries into SUITE_MANIFEST.json (run after build_suite.py, which rewrites the manifest).
b16k (books_en only) is left out: longer than the 4096 training context; keep it for the long-context eval."""
import glob, json, os, sys
LM = sys.argv[1] if len(sys.argv) > 1 else "/opt/evalsuite/valsuite/lm"
R = "/opt/evalsuite"
G = {"bpb_code": ["code_py", "code_doc"], "bpb_stem": ["science_en", "edubooks_en", "papers_en"], "bpb_math": ["math_en", "mathweb_en"],
     "bpb_en": ["wiki_en", "edu_en", "books_en"], "bpb_zh": ["wiki_zh"]}


def main():
    man_p = f"{R}/SUITE_MANIFEST.json"; man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    for t, slices in G.items():
        items = []
        for s in slices:
            for b in ("b1k", "b4k"):
                p = f"{LM}/{s}.{b}.jsonl"
                if not os.path.exists(p): continue
                for l in open(p):
                    d = json.loads(l)
                    items.append(dict(id=f"{t}:{d['id']}", task=t, type="lm", category=f"{s}:{b}", text=d["text"], lang=d.get("lang", "")))
        if not items: print("EMPTY", t, flush=True); continue
        for sub in ("full", "subset"):
            with open(f"{R}/{sub}/{t}.jsonl", "w") as fo:
                for r in items: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        cats = {}
        for r in items: cats[r["category"]] = cats.get(r["category"], 0) + 1
        man[t] = dict(type="lm", n_full=len(items), n_subset=len(items), method="full (valsuite suite_v1 held-out)", chars=sum(len(r["text"]) for r in items),
                      categories=cats, report="BPB per category and char-weighted overall")
        print("OK", t, man[t], flush=True)
    json.dump(man, open(man_p, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
