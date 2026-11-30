#!/usr/bin/env python3
"""extra_sources.py - capability sources added (goal: IF, reasoning, real-problem code, all-subject
knowledge, common sense). Downloads parquet/jsonl from HF (HF_HOME=/opt/hf_home) and writes clean/<group>/<source>/part-NNNN.jsonl.zst
(+ .fdone, qf.h64) so decontam / sig / dedup / build_reels pick them up. TRAIN splits only; 13-gram decontamination against the
eval sets (incl. test splits of the same benchmarks) runs afterwards in decontam.py.

  code_contests  deepmind/code_contests train   cc-by-4.0  problem + up to 2 correct Python 3 solutions (shortest first), plain text
  apps_train     codeparrot/apps train          mit        problem + up to 2 solutions, plain text
  bench_train    train splits of knowledge / commonsense / reading benchmarks (MMLU auxiliary_train, ARC, OpenBookQA, SciQ,
                 CommonsenseQA, HellaSwag, WinoGrande, RACE, SQuAD v2, BoolQ, GSM8K, MATH) rendered as question -> answer text
                 (multiple choice with letter answer, plus the answer text), group en_ref, domain bench_train (<= 1% of the mix)
usage: extra_sources.py SOURCE [--max N]
"""
import argparse, glob, hashlib, json, os, random, re, sys, unicodedata
import zstandard as zstd

R = "/opt/fd1t"


def canon_hash(text):
    c = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return int.from_bytes(hashlib.blake2b(c.encode("utf-8", "replace"), digest_size=8).digest(), "little")


class Out:
    def __init__(self, group, source, license, part_docs=50000):
        self.d = f"{R}/clean/{group}/{source}"; os.makedirs(self.d, exist_ok=True)
        self.g, self.s, self.l, self.pd = group, source, license, part_docs; self.part = 0; self.n = 0; self.kept = 0; self.seen = set(); self._open()

    def _open(self):
        self.p = f"{self.d}/part-{self.part:04d}.jsonl.zst"; self.fh = open(self.p + ".tmp", "wb"); self.w = zstd.ZstdCompressor(level=6).stream_writer(self.fh)

    def _close(self):
        self.w.close(); self.fh.close()
        if self.n: os.replace(self.p + ".tmp", self.p); open(self.p + ".fdone", "w").write("ok\n")
        else: os.remove(self.p + ".tmp")

    def add(self, text, lang="en", meta=None):
        text = text.strip()
        if len(text) < 40: return
        h = canon_hash(text)
        if h in self.seen: return
        self.seen.add(h)
        rec = dict(id=f"{self.s}:{h:016x}", text=text, source=self.s, group=self.g, lang=lang, license=self.l, meta=meta or {}, qf=dict(h64=f"{h:016x}"))
        self.w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode()); self.n += 1; self.kept += 1
        if self.n >= self.pd: self._close(); self.part += 1; self.n = 0; self._open()

    def close(self):
        self._close(); json.dump(dict(kept=self.kept), open(f"{self.d}/EXTRA_STATS.json", "w")); print(self.s, "kept", self.kept)


def dl(repo, patterns, revision=None):
    from huggingface_hub import snapshot_download
    p = snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, revision=revision, local_dir=f"{R}/raw/extra/{repo.replace('/', '__')}", max_workers=4)
    return p


def parquet_rows(files):
    import pyarrow.parquet as pq
    for f in sorted(files):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=512):
            yield from b.to_pylist()


def code_contests(a):
    p = dl("deepmind/code_contests", ["data/train-*"]); o = Out("code", "code_contests", "cc-by-4.0 (deepmind/code_contests)")
    for r in parquet_rows(glob.glob(f"{p}/data/train-*.parquet")):
        sols = r.get("solutions") or {}; langs = sols.get("language") or []; codes = sols.get("solution") or []
        py = sorted((c for l, c in zip(langs, codes) if l == 3 and 0 < len(c) <= 4000), key=len)[:2]
        desc = (r.get("description") or "").strip()
        if not py or not desc or len(desc) > 8000: continue
        for c in py:
            o.add(f"Problem:\n{desc}\n\nPython 3 solution:\n```python\n{c.strip()}\n```", meta=dict(name=r.get("name"), difficulty=r.get("difficulty")))
        if a.max and o.kept >= a.max: break
    o.close()


def apps_train(a):
    p = dl("codeparrot/apps", ["train.jsonl"]); o = Out("code", "apps_train", "mit (codeparrot/apps)")
    for line in open(f"{p}/train.jsonl"):
        r = json.loads(line)
        try: sols = json.loads(r.get("solutions") or "[]")
        except Exception: continue
        sols = sorted((s for s in sols if 0 < len(s) <= 4000), key=len)[:2]; q = (r.get("question") or "").strip()
        if not sols or not q or len(q) > 8000: continue
        start = (r.get("starter_code") or "").strip()
        for s in sols:
            o.add(f"Problem:\n{q}\n" + (f"\nStarter code:\n```python\n{start}\n```\n" if start else "") + f"\nPython 3 solution:\n```python\n{s.strip()}\n```")
    o.close()


L = "ABCDEFGHIJ"


def mc(q, choices, ans_idx, ctx=None):
    s = (f"{ctx.strip()}\n\n" if ctx else "") + f"Question: {q.strip()}\n" + "\n".join(f"{L[i]}. {c}" for i, c in enumerate(choices))
    return s + f"\nAnswer: {L[ans_idx]}. {choices[ans_idx]}"


def bench_train(a):
    o = Out("en_ref", "bench_train", "train splits of public benchmarks (licences per dataset; see BENCH_TRAIN_SOURCES in code)")
    jobs = [
        ("cais/mmlu", ["auxiliary_train/*"], None, "mmlu_aux"), ("allenai/ai2_arc", ["ARC-Challenge/train-*", "ARC-Easy/train-*"], None, "arc"),
        ("allenai/openbookqa", ["main/train-*"], None, "obqa"), ("allenai/sciq", ["data/train-*", "train-*"], None, "sciq"),
        ("tau/commonsense_qa", ["data/train-*"], None, "csqa"), ("Rowan/hellaswag", ["data/train-*"], None, "hellaswag"),
        ("allenai/winogrande", ["winogrande_xl/train-*"], None, "winogrande"), ("ehovy/race", ["all/train-*"], None, "race"),
        ("rajpurkar/squad_v2", ["squad_v2/train-*"], None, "squad"), ("google/boolq", ["data/train-*"], None, "boolq"),
        ("openai/gsm8k", ["main/train-*"], None, "gsm8k"), ("EleutherAI/hendrycks_math", ["*/train-*"], None, "math"),
    ]
    for repo, pats, rev, tag in jobs:
        try:
            p = dl(repo, pats, rev); files = [f for pat in pats for f in glob.glob(f"{p}/{pat}")]
            if not files: p = dl(repo, pats, "refs/convert/parquet"); files = [f for pat in pats for f in glob.glob(f"{p}/{pat}")]
        except Exception as e:
            print("skip", repo, type(e).__name__, str(e)[:120]); continue
        n0 = o.kept
        for r in parquet_rows([f for f in files if f.endswith(".parquet")]):
            try:
                if tag == "mmlu_aux":
                    x = r.get("train") or r; o.add(mc(x["question"], x["choices"], int(x["answer"])))
                elif tag == "arc":
                    ch = r["choices"]; i = list(ch["label"]).index(r["answerKey"]); o.add(mc(r["question"], list(ch["text"]), i))
                elif tag == "obqa":
                    ch = r["choices"]; i = list(ch["label"]).index(r["answerKey"]); o.add(mc(r["question_stem"], list(ch["text"]), i))
                elif tag == "sciq":
                    ch = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]; random.Random(r["question"]).shuffle(ch)
                    o.add(mc(r["question"], ch, ch.index(r["correct_answer"]), r.get("support")))
                elif tag == "csqa":
                    ch = r["choices"]; i = list(ch["label"]).index(r["answerKey"]); o.add(mc(r["question"], list(ch["text"]), i))
                elif tag == "hellaswag":
                    o.add(r["ctx"].strip() + " " + r["endings"][int(r["label"])].strip())
                elif tag == "winogrande":
                    opt = r["option1"] if r["answer"] == "1" else r["option2"]; o.add(r["sentence"].replace("_", opt))
                elif tag == "race":
                    i = L.index(r["answer"]); o.add(mc(r["question"], r["options"], i, r["article"]))
                elif tag == "squad":
                    ans = r["answers"]["text"]; o.add(f"{r['context'].strip()}\n\nQuestion: {r['question'].strip()}\nAnswer: {ans[0] if ans else 'The passage does not say.'}")
                elif tag == "boolq":
                    o.add(f"{r['passage'].strip()}\n\nQuestion: {r['question'].strip()}?\nAnswer: {'Yes' if r['answer'] else 'No'}")
                elif tag == "gsm8k":
                    sol, fin = r["answer"].split("####"); sol = re.sub(r"<<[^>]*>>", "", sol).strip()
                    o.add(f"Problem: {r['question'].strip()}\n\nSolution:\n{sol}\nThe answer is {fin.strip()}.")
                elif tag == "math":
                    if len(r["solution"]) <= 2500: o.add(f"Problem: {r['problem'].strip()}\n\nSolution: {r['solution'].strip()}")
            except Exception:
                continue
        print(tag, o.kept - n0, flush=True)
    o.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("source"); ap.add_argument("--max", type=int, default=0); a = ap.parse_args()
    dict(code_contests=code_contests, apps_train=apps_train, bench_train=bench_train)[a.source](a)
