#!/usr/bin/env python3
"""build_completion1000.py - 1,000 completion prompts for base-model generation quality ( 2026-11-30).
Plain-text completion (NO chat template): the base model continues a held-out document. Sources = evalsci valsuite suite_v1 slices,
which are in the training decon index (master_index13 vs_lm_*), so the flagship never trains on them (unseen by construction).
  en_cont 250 (edu_en, wiki_en)  zh_cont 250 (wiki_zh)  knowledge 100 (science_en, edubooks_en)  long 100 (books_en b16k, 8k-char prompts)
  code 100 (code_py, code_doc)  math 100 (math_en, mathweb_en)  dialogue 100 (filled on the pod from reels_s1/heldout/chat.jsonl)
Cut point: 35-65% into the document at a line / sentence boundary; prompt = up to 2,000 chars before it (long: 8,000), reference = the
next 600 chars. Record: {id, category, prompt, reference, max_new_tokens}. Scored by gen_quality.py: rep-4gram ratio, distinct-2/3/4,
EOS rate, loop rate (same 20-token span >= 3 times), plus LLM-as-judge (fluency / coherence / naturalness, 1-5)."""
import json, random, re, sys, os
V = sys.argv[1] if len(sys.argv) > 1 else "/path/to/Epode-Saga7B/pretrain_next/evalsci/valsuite/suite_v1/lm"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/path/to/Epode-Saga7B/pretrain_next/evalsuite/completion1000.jsonl"
PLAN = [("en_cont", ["edu_en.b1k", "edu_en.b4k", "wiki_en.b1k", "wiki_en.b4k"], 250, 2000, 256),
        ("zh_cont", ["wiki_zh.b1k", "wiki_zh.b4k"], 250, 2000, 256),
        ("knowledge", ["science_en.b1k", "science_en.b4k", "edubooks_en.b1k", "edubooks_en.b4k"], 100, 2000, 256),
        ("long", ["books_en.b16k"], 100, 8000, 384),
        ("code", ["code_py.b1k", "code_py.b4k", "code_doc.b1k"], 100, 2000, 256),
        ("math", ["math_en.b1k", "math_en.b4k", "mathweb_en.b1k", "mathweb_en.b4k"], 100, 2000, 256)]


def text_of(r):
    return r.get("text") or r.get("doc") or ""


def cut(t, ctx, rnd):
    lo, hi = int(len(t) * 0.35), int(len(t) * 0.65)
    cands = [m.end() for m in re.finditer(r"(\n|(?<=[.!?。！？])\s?)", t[lo:hi])]
    k = lo + (rnd.choice(cands) if cands else (hi - lo) // 2)
    return t[max(0, k - ctx):k], t[k:k + 600]


def main():
    rnd = random.Random(20261130); out = []
    for cat, files, n, ctx, mx in PLAN:
        docs = []
        for f in files:
            p = f"{V}/{f}.jsonl"
            if os.path.exists(p): docs += [(f, json.loads(l)) for l in open(p)]
        docs = [(f, r) for f, r in docs if len(text_of(r)) >= (400 if cat == "zh_cont" else 1200)]
        rnd.shuffle(docs)
        for i, (f, r) in enumerate(docs[:n]):
            pr, ref = cut(text_of(r), ctx, rnd)
            out.append(dict(id=f"{cat}:{i}", category=cat, source=f, prompt=pr, reference=ref, max_new_tokens=mx))
        print(cat, min(n, len(docs)), "of", len(docs))
    with open(OUT, "w") as fo:
        for r in out: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TOTAL", len(out), "->", OUT)


if __name__ == "__main__":
    main()
