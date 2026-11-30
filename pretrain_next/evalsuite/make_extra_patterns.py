#!/usr/bin/env python3
"""make_extra_patterns.py - verbatim-leak patterns for eval sets NOT in the training decon index ( 2026-11-30).
For every item of the uncovered tasks: up to two 50-character windows from the middle of the item text (question, or question +
choices for short items; reading passages taken only where the passage is not Wikipedia), whitespace collapsed, lowercased.
Windows that occur in >= 3 different items are generic phrasing and are dropped. One pattern per line -> grep -F -i -f.
Covers: copa logiqa mmlu_cf mathqa svamp amc23 rte anli wic chid chinese_simpleqa cmrc2018 (questions only) plus agieval/c3 extras.
Sentence-pair sets with very short sentences (afqmc, ocnli) are left out: their sentences are everyday phrases (no reliable signal)."""
import collections, json, re, sys
R = "/opt/evalsuite/full"
TASKS = {"copa": "q", "logiqa": "cq", "mmlu_cf": "qc", "mathqa": "q", "svamp": "p", "amc23": "p", "rte": "q", "anli": "q", "wic": "q",
         "chid": "all", "chinese_simpleqa": "p", "cmrc2018": "pq"}
WS = re.compile(r"\s+")


def item_text(r, mode):
    if r["type"] == "mc":
        if mode == "cq": return r["context"] + " " + r["question"]
        if mode == "qc": return r["question"] + " " + " ".join(r["choices"])
        return r["question"]
    if r["type"] == "gen":
        p = r["prompt"]
        if mode == "pq":   # cmrc2018: keep only the question line (the passage is Chinese Wikipedia, which we train on)
            m = re.search(r"问题：(.*)\n", p); return m.group(1) if m else ""
        return p
    return json.dumps(r, ensure_ascii=False)


def windows(t, w=50):
    t = WS.sub(" ", t.strip().lower()).replace("\\", "")
    if len(t) < 30: return []
    if len(t) <= w: return [t]
    mid = len(t) // 2; out = [t[max(0, mid - w):mid], t[mid:mid + w]]
    return [x for x in out if len(x) >= 30]


def main():
    cnt = collections.Counter(); per = {}
    pats = collections.defaultdict(set)
    for t, mode in TASKS.items():
        try:
            rows = [json.loads(l) for l in open(f"{R}/{t}.jsonl")]
        except FileNotFoundError:
            per[t] = "missing"; continue
        n = 0
        for r in rows:
            it = item_text(r, mode); key = WS.sub(" ", it.strip().lower())          # same item duplicated across files counts once
            for x in windows(it):
                pats[x].add(key); n += 1
        per[t] = n
    keep = [p for p, ids in pats.items() if len(ids) < 3]
    with open("/opt/evalsuite/decon_extra_patterns.txt", "w") as fo:
        for p in sorted(keep): fo.write(p + "\n")
    json.dump(dict(per_task=per, patterns=len(keep), generic_dropped=len(pats) - len(keep)), open("/opt/evalsuite/decon_extra_patterns.meta.json", "w"), indent=1)
    print("PATTERNS", len(keep), per)


if __name__ == "__main__":
    main()
