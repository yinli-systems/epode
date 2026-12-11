"""rc_local (eval pod; 12-09): reading-comprehension tasks for the flag_eval pipeline.
drop3own : the evalsci/nlu_bench/drop3_own.py protocol as an lm-eval task, so the flagship (which the HF-only script cannot load) gets the
           same numbers as the 11 reference models scored with it: first 500 validation docs, 3 fixed train shots (the first 3 short
           single-answer train docs), "Passage/Question/Answer" prompt, greedy, stop at newline, <= 32 tokens, lm-eval's own DROP EM/F1.
squad2own: SQuAD v2 (rajpurkar/squad_v2, every 6th validation doc = 1,979), 3 fixed train shots (2 answerable, 1 unanswerable answered
           'unanswerable'), stop at newline, <= 32 tokens; EM/F1 with the official SQuAD normalisation; an unanswerable gold counts as
           correct when the answer normalises to 'unanswerable' or is empty. Own protocol: compare models scored with it, not papers."""
import collections, re, string
import datasets
from lm_eval.tasks.drop import utils as DU
_shots = None
def _drop_shots():
    global _shots
    if _shots is None:
        tr = DU.process_docs(datasets.load_dataset("EleutherAI/drop", split="train")); s = []
        for d in tr:
            g = d["answers"][0] if d["answers"] else None
            if g and len(d["passage"]) < 1500 and len(g) == 1 and len(g[0]) < 30: s.append((d["passage"].strip(), d["question"], g[0]))
            if len(s) == 3: break
        _shots = "".join(f"Passage: {p}\nQuestion: {q}\nAnswer: {a}\n\n" for p, q, a in s)
    return _shots
def drop_docs(ds): return DU.process_docs(ds).select(range(500))
def drop_text(d): return _drop_shots() + f"Passage: {d['passage'].strip()}\nQuestion: {d['question']}\nAnswer:"
def drop_target(d): return d["answers"][0][0] if d["answers"] and d["answers"][0] else ""
def drop_results(doc, results): return DU.process_results(doc, [results[0].strip()])

_sq = None
def _squad_shots():
    global _sq
    if _sq is None:
        tr = datasets.load_dataset("rajpurkar/squad_v2", split="train"); ans, una = [], None
        for d in tr:
            if len(d["context"]) > 900: continue
            if d["answers"]["text"] and len(ans) < 2 and len(d["answers"]["text"][0]) < 30: ans.append(d)
            elif not d["answers"]["text"] and una is None: una = d
            if len(ans) == 2 and una is not None: break
        shots = [ans[0], una, ans[1]]
        _sq = "".join(f"Title: {d['title'].replace('_', ' ')}\nBackground: {d['context'].strip()}\nQuestion: {d['question'].strip()}\nAnswer: "
                      f"{d['answers']['text'][0] if d['answers']['text'] else 'unanswerable'}\n\n" for d in shots)
    return _sq
def squad_docs(ds): return ds.select(range(0, len(ds), 6))
def squad_text(d): return _squad_shots() + f"Title: {d['title'].replace('_', ' ')}\nBackground: {d['context'].strip()}\nQuestion: {d['question'].strip()}\nAnswer:"
def squad_target(d): return d["answers"]["text"][0] if d["answers"]["text"] else "unanswerable"
def _norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation)); s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
def _f1(p, g):
    pt, gt = _norm(p).split(), _norm(g).split()
    if not pt or not gt: return float(pt == gt)
    c = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if c == 0: return 0.0
    pr, rc = c / len(pt), c / len(gt); return 2 * pr * rc / (pr + rc)
def squad_results(doc, results):
    p = results[0].strip()
    golds = doc["answers"]["text"]
    if not golds:
        ok = float(_norm(p) in ("unanswerable", "")); return {"exact": ok, "f1": ok, "noans_exact": ok}
    em = max(float(_norm(p) == _norm(g)) for g in golds); f1 = max(_f1(p, g) for g in golds)
    return {"exact": em, "f1": f1, "hasans_exact": em}
