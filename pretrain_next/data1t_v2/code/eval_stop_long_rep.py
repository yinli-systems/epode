#!/usr/bin/env python3
"""eval_stop_long_rep.py - per-checkpoint kit for STOP_LONG_REP_zh.md (stop / long-context / repetition). Model-agnostic: step 1 writes
prompt files, the trainer side generates (greedy) and scores log-probs with its own model code, step 3 computes the metrics here.

  eval_stop_long_rep.py prompts OUT_DIR [--heldout ROOT/heldout] [--n 200]
      OUT_DIR/stop_prompts.jsonl      short questions / instructions in plain and chat format (expect EOT or END within 256 tokens)
      OUT_DIR/rep_prompts.jsonl       open-ended prompts for 1-2K token continuations (repetition metrics)
      OUT_DIR/niah_{4k,8k,16k,32k}.jsonl  needle-in-a-haystack + 2-hop + state-tracking items built from held-out real text (answer known)
      OUT_DIR/longppl_docs.jsonl      held-out documents >= 16K tokens for PPL-by-position
  (trainer side) generations.jsonl rows {id, kind, prompt_id, output_ids, output_text, stopped_by: "eot"|"end"|"maxlen"}
                 longppl.jsonl rows {id, token_nll: [...]}
  eval_stop_long_rep.py score OUT_DIR GENERATIONS.jsonl [LONGPPL.jsonl] -> metrics.json:
      stop_rate_256 (share stopped by EOT/END within 256 tokens), maxlen_rate, rep4 (share of repeated 4-grams), same_sentence_x3 rate,
      distinct-1/2, niah accuracy per length, PPL by position bucket (0-2K, 2-4K, 4-8K, 8-16K, 16-32K) and its slope (must not rise at the end).
Gate (nonreg): every metric must not regress vs the previous checkpoint; rep4 / x3 / maxlen must be <= the Saga x24q reference.
"""
import sys, os, json, glob, random, re, collections, math

STOP_EN = ["What is the capital of France?", "Give one synonym for 'happy'.", "Translate 'good morning' into Chinese.", "What is 17 + 25?",
           "Name the largest planet in our solar system.", "Write one sentence about the ocean.", "Is 91 a prime number? Answer yes or no.",
           "List three primary colours.", "What year did World War II end?", "Define photosynthesis in one sentence."]
STOP_ZH = ["中国的首都是哪里？", "请用一句话解释什么是光合作用。", "17 加 25 等于多少？", "把“谢谢”翻译成英文。", "列出三种常见的水果。",
           "太阳系最大的行星是哪一颗？", "91 是质数吗？请回答是或否。", "写一句关于春天的话。", "第二次世界大战哪一年结束？", "请给出“快乐”的一个近义词。"]
REP_PROMPTS = ["Write a detailed essay about the history of the printing press.", "Tell a long story about a lighthouse keeper.",
               "Explain how neural networks learn, step by step, at length.", "请写一篇关于长江的长文。", "讲一个关于小镇图书馆的长故事。",
               "Describe a walk through a busy city market in great detail.", "详细介绍一下中国古代的造纸术。"]


def prompts(out, heldout=None, n=200):
    os.makedirs(out, exist_ok=True); rng = random.Random(0)
    with open(f"{out}/stop_prompts.jsonl", "w") as fo:
        i = 0
        for q in (STOP_EN + STOP_ZH) * max(1, n // 20):
            for fmt in ("plain", "chat"):
                fo.write(json.dumps(dict(id=f"stop{i}", kind="stop", format=fmt, prompt=q if fmt == "plain" else None,
                                         messages=[dict(role="user", content=q)] if fmt == "chat" else None), ensure_ascii=False) + "\n"); i += 1
    with open(f"{out}/rep_prompts.jsonl", "w") as fo:
        for i, q in enumerate(REP_PROMPTS * 4): fo.write(json.dumps(dict(id=f"rep{i}", kind="rep", prompt=q, max_new_tokens=2048), ensure_ascii=False) + "\n")
    texts = []
    for f in sorted(glob.glob(f"{heldout}/*.jsonl")) if heldout else []:
        texts += [json.loads(l) for l in open(f)][:3000]
    rng.shuffle(texts)
    for L, chars in (("4k", 14000), ("8k", 28000), ("16k", 56000), ("32k", 112000)):
        with open(f"{out}/niah_{L}.jsonl", "w") as fo:
            for i in range(n):
                hay = []; size = 0
                while size < chars and texts:
                    t = texts[rng.randrange(len(texts))]; hay.append(t); size += len(t)
                hay = "\n\n".join(hay)[:chars]; kind = ["needle", "2hop", "state"][i % 3]; code = rng.randint(10000, 99999); name = f"vault-{rng.randint(100, 999)}"
                if kind == "needle":
                    ins = f"The access code for {name} is {code}."; q = f"What is the access code for {name}?"; ans = str(code)
                elif kind == "2hop":
                    alias = f"door-{rng.randint(100, 999)}"; ins = f"{alias} opens {name}. The access code for {name} is {code}."; q = f"What code opens the vault that {alias} opens?"; ans = str(code)
                else:
                    x = rng.randint(1, 50); d = rng.randint(1, 9); ins = f"Counter A starts at {x}."; ins2 = f"Counter A is increased by {d}."; q = "What is the final value of counter A?"; ans = str(x + d)
                pos = rng.random(); cut = int(len(hay) * pos); doc = hay[:cut] + "\n" + ins + "\n" + hay[cut:]
                if kind == "state": cut2 = int(len(doc) * (pos + (1 - pos) * rng.random())); doc = doc[:cut2] + "\n" + ins2 + "\n" + doc[cut2:]
                fo.write(json.dumps(dict(id=f"niah{L}_{i}", kind="niah", length=L, subkind=kind, prompt=doc + "\n\nQuestion: " + q + "\nAnswer:", answer=ans, depth=round(pos, 3)), ensure_ascii=False) + "\n")
    with open(f"{out}/longppl_docs.jsonl", "w") as fo:
        for t in [t for t in texts if len(t) > 60000][:n]: fo.write(json.dumps(dict(text=t), ensure_ascii=False) + "\n")
    print("prompts written to", out)


def ngrams(toks, n): return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def score(out, gen, lppl=None):
    rows = [json.loads(l) for l in open(gen)]; m = collections.defaultdict(list)
    for r in rows:
        k = r["kind"]; ids = r.get("output_ids") or []
        if k == "stop":
            m["stop_rate_256"].append(r.get("stopped_by") in ("eot", "end") and len(ids) <= 256); m["maxlen_rate"].append(r.get("stopped_by") == "maxlen")
        if k == "rep":
            g4 = ngrams(ids, 4); m["rep4"].append(1 - len(set(g4)) / max(1, len(g4)))
            sents = [s.strip() for s in re.split(r"[.!?。！？\n]", r.get("output_text", "")) if len(s.strip()) > 8]
            m["same_sentence_x3"].append(any(sents[i] == sents[i + 1] == sents[i + 2] for i in range(len(sents) - 2)))
            m["distinct1"].append(len(set(ids)) / max(1, len(ids))); g2 = ngrams(ids, 2); m["distinct2"].append(len(set(g2)) / max(1, len(g2)))
            m["rep_maxlen_rate"].append(r.get("stopped_by") == "maxlen")
        if k == "niah":
            m[f"niah_{r['length']}"].append(str(r.get("answer", "")).strip() in r.get("output_text", "")[:64])
    res = {k: round(sum(v) / len(v), 4) for k, v in m.items()}
    if lppl:
        B = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]; acc = {b: [] for b in B}
        for l in open(lppl):
            nll = json.loads(l)["token_nll"]
            for b in B:
                seg = nll[b[0]:b[1]]
                if seg: acc[b].append(sum(seg) / len(seg))
        res["ppl_by_pos"] = {f"{a}-{b}": round(math.exp(sum(v) / len(v)), 3) for (a, b), v in acc.items() if v}
        vals = list(res["ppl_by_pos"].values()); res["ppl_tail_rises"] = bool(len(vals) >= 2 and vals[-1] > vals[-2] * 1.02)
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        h = sys.argv[sys.argv.index("--heldout") + 1] if "--heldout" in sys.argv else None
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 200
        prompts(sys.argv[2], h, n)
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
