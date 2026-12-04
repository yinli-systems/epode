#!/usr/bin/env python3
"""compact_transform.py SAMPLE.jsonl [...] (eval pod CPU; 2026-12-04 23:05 Dubai
Lossless-for-content clean-up of generated documents, and how many of OUR tokens it saves:
  1 drop      empty / refusal / "No table" / truncated outputs; math items without a question or without a numeric answer; math items with
              an arithmetic statement that is wrong (chain "a op b = c" checked); FAQ/tutorial under 60 words
  2 strip     chat boilerplate lines at the start/end ("Here is the rewritten document as a tutorial:", "Sure!", "I hope this helps")
  3 compact   markdown tables: alignment rows (|---|:--:|) removed, outer pipes and cell padding removed ("a | b | c"); 2-column tables
              become "key: value" lines; bold/italic markers (**, __) removed; runs of blank lines collapsed
Prints per file: kept share, tokens before/after (mean per kept doc), layout-token share before/after; writes <file>.clean.jsonl;
prints 2 before/after examples per file."""
import json, re, sys
import numpy as np
from tokenizers import Tokenizer
T = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
LAYOUT = re.compile(r"^[\s|\-*#=_:`~>+.]*$")
VL = np.zeros(T.get_vocab_size(), dtype=bool)
for t, i in T.get_vocab().items():
    s = T.decode([i]); VL[i] = bool(s) and bool(LAYOUT.match(s))
DEGEN = re.compile(r"^\s*no (?:table|question|math|problem|faq)|i(?:'m| am) sorry|cannot (?:create|generate)|not possible to (?:create|generate)|"
                   r"does not contain (?:any )?(?:numerical|data|information)", re.I | re.M)
HEAD = re.compile(r"^\s*(?:sure[!,.]?|certainly[!,.]?|of course[!,.]?|here(?:'s| is| are) (?:the|a|an|your) [^\n]{0,120}?:|"
                  r"(?:the )?(?:rewritten|revised) (?:document|text)[^\n]{0,80}:)\s*\n", re.I)
TAIL = re.compile(r"\n[^\n]*(?:i hope this (?:helps|tutorial|faq)|let me know if|feel free to (?:ask|reach))[^\n]*\s*$", re.I)
ARITH = re.compile(r"(?<![\w.,$%)(/^])((?:\d[\d,]*(?:\.\d+)?\s*[+\-*/×÷]\s*)+\d[\d,]*(?:\.\d+)?)\s*=\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d.,]*\s*[+\-*/×÷^%(])")


def arith_bad(t):
    for m in ARITH.finditer(t):
        e = m.group(1).replace(",", "").replace("×", "*").replace("÷", "/")
        try:
            v = eval(e, {"__builtins__": {}}, {}); c = float(m.group(2).replace(",", ""))
        except Exception:
            continue
        if abs(v - c) > 0.011 * max(1.0, abs(c)): return True
    return False


def table_compact(block):
    rows = [l.strip() for l in block if l.strip()]
    rows = [r for r in rows if not re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", r)]
    cells = []
    for r in rows:
        c = [x.strip() for x in r.strip("|").split("|")]
        if cells and len(c) == len(cells[-1]) and c[0] == "" and any(c[1:]):          # wrapped continuation line of the row above
            cells[-1] = [(a + " " + b).strip() if b else a for a, b in zip(cells[-1], c)]
        else:
            cells.append(c)
    if cells and all(len(c) == 2 for c in cells):
        return [f"{a}: {b}" for a, b in cells]
    return [" | ".join(c) for c in cells]


def compact(t):
    t = HEAD.sub("", t, count=1); t = TAIL.sub("", t)
    out, buf = [], []
    for line in t.split("\n"):
        if line.lstrip().startswith("|"): buf.append(line); continue
        if buf: out += table_compact(buf); buf = []
        out.append(line)
    if buf: out += table_compact(buf)
    t = "\n".join(l for l in out if not re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", l))
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t); t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def keep(t, kind):
    if len(t.strip()) < 40 or DEGEN.search(t[:400]): return False
    if kind == "math":
        if "?" not in t or not re.search(r"\d", t[-200:]) or arith_bad(t): return False
    if kind in ("faq", "tutorial") and len(t.split()) < 60: return False
    return True


for f in sys.argv[1:]:
    kind = next((k for k in ("math", "table", "faq", "tutorial") if k in f), "other")
    rows = [json.loads(l) for l in open(f)]; ex = []; tb, ta, lb, la, kept = [], [], [], [], []
    with open(f[:-6] + ".clean.jsonl", "w") as fo:
        for r in rows:
            t = r["text"]; fin = (r.get("meta") or {}).get("finish")
            ok = keep(t, kind) and fin != "length"
            if not ok: continue
            c = compact(t); a, b = T.encode(t, add_special_tokens=False).ids, T.encode(c, add_special_tokens=False).ids
            tb.append(len(a)); ta.append(len(b)); lb.append(VL[np.array(a)].mean() if a else 0); la.append(VL[np.array(b)].mean() if b else 0)
            kept.append(1); r2 = dict(r, text=c); fo.write(json.dumps(r2, ensure_ascii=False) + "\n")
            if len(ex) < 2 and len(a) - len(b) > 15: ex.append((t[:700], c[:700]))
    n = len(rows); k = len(kept)
    print(f"== {f.split('/')[-1]}: kept {k}/{n} ({100*k/max(1,n):.1f}%); tokens/doc {np.mean(tb):.0f} -> {np.mean(ta):.0f} "
          f"(-{100*(1-sum(ta)/max(1,sum(tb))):.1f}%); layout tokens {100*np.mean(lb):.1f}% -> {100*np.mean(la):.1f}%", flush=True)
    for a, b in ex: print("--- BEFORE\n" + a + "\n--- AFTER\n" + b + "\n")
