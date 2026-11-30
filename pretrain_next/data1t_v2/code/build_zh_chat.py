#!/usr/bin/env python3
"""build_zh_chat.py OUT_DIR - Chinese chat slice: oasst2 (zh trees, best-ranked path), Mxode/Chinese-Instruct (kept
subsets only), m-a-p/COIG-CQIA (kept subsets only; licence field missing on the card - accepted).
Rules (same as build_chat_slice + zh specifics): replies <= 2000 chars, <= 8 messages, no literal special tokens, no foreign identity claims,
no long-CoT/R1 distills, no chat-style code subsets (KodCode lesson), no exam/benchmark-like subsets, refusals/safety boilerplate capped at
5% of the slice, exact prompt dedup, 13-gram decontamination of the rendered text (master_index13, strict).
Output OUT_DIR/zh_chat.jsonl.zst rows {id, messages, source, lang, text} + stats.json."""
import sys, os, io, json, re, glob, hashlib, random, collections
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{H}/pipeline")
import numpy as np, zstandard as zstd
MX_KEEP = ["firefly", "magpie", "stem_zh", "industryinstruction", "disc-law", "chinese-medical", "infinity-instruct", "neo_sft_phase2", "coig-cqia"]
MX_DROP = {"chinese-reasoning-distil": "long CoT distill", "dpsk-r1-distil": "R1 long CoT", "psycho-10k-dpsk-r1": "R1 long CoT", "sof-c-zh": "chat-style code (KodCode lesson)",
           "Chinese-QA-AFAF": "unknown provenance"}
CQ_DROP = {"exam": "exam items (benchmark-adjacent)", "logi_qa": "LogiQA (eval-adjacent)", "coig_pc": "mixed prompt collection", "segmentfault": "chat-style code"}
SPECIAL = re.compile(r"<\|[a-z_/0-9]+\|>|<\|endoftext\|>|<\|im_(start|end)\|>")
IDENT = re.compile(r"(?i)\bChatGPT\b|\bGPT-4\b|OpenAI|我是(ChatGPT|通义|文心|Kimi|豆包|讯飞)|由(OpenAI|百度|阿里|智谱)(开发|训练)")
REFUSE = re.compile(r"(作为一个?(人工智能|AI|语言模型)|抱歉，我(无法|不能)|对不起，我(无法|不能)|我不能(提供|回答|协助)|I'm sorry|As an AI)")
CJK = re.compile(r"[一-鿿]")


def dl(repo, path, out):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, path, repo_type="dataset", local_dir=out)


def files(repo):
    from huggingface_hub import HfApi
    return [f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True) if hasattr(f, "size")]


def oasst2(raw):
    import pyarrow.parquet as pq
    rows = []
    for p in [x for x in files("OpenAssistant/oasst2") if x.startswith("data/") and x.endswith(".parquet")]:
        rows += pq.read_table(dl("OpenAssistant/oasst2", p, raw)).to_pylist()
    by = collections.defaultdict(list); msg = {}
    for r in rows:
        if r.get("deleted") or str(r.get("review_result")) == "False": continue
        msg[r["message_id"]] = r; by[r.get("parent_id")].append(r)
    out = []
    for r in rows:
        if r.get("parent_id") is not None or r.get("lang") != "zh" or r["message_id"] not in msg: continue
        conv = [dict(role="user", content=r["text"])]; cur = r
        while True:
            kids = [k for k in by.get(cur["message_id"], []) if k["role"] == "assistant"]
            if not kids: break
            best = sorted(kids, key=lambda k: (k.get("rank") is None, k.get("rank") or 0))[0]
            conv.append(dict(role="assistant", content=best["text"]))
            nxt = [k for k in by.get(best["message_id"], []) if k["role"] == "prompter"]
            if not nxt or len(conv) >= 8: break
            cur = nxt[0]; conv.append(dict(role="user", content=cur["text"]))
        if conv[-1]["role"] == "user": conv = conv[:-1]
        if len(conv) >= 2: out.append(("oasst2_zh", r["message_id"], conv))
    return out


def mxode(raw):
    out = []
    for p in files("Mxode/Chinese-Instruct"):
        sub = p.split("/")[0]
        if sub not in MX_KEEP or not p.endswith((".jsonl", ".json", ".parquet")): continue
        f = dl("Mxode/Chinese-Instruct", p, raw)
        it = (json.loads(l) for l in open(f, encoding="utf-8") if l.strip()) if not f.endswith(".parquet") else __import__("pyarrow.parquet", fromlist=["x"]).read_table(f).to_pylist()
        for i, r in enumerate(it):
            q, a = r.get("prompt") or r.get("instruction"), r.get("response") or r.get("output")
            if q and a: out.append((f"mxode_{sub}", r.get("id") or f"{sub}{i}", [dict(role="user", content=q), dict(role="assistant", content=a)]))
    return out


def cqia(raw):
    out = []
    for p in files("m-a-p/COIG-CQIA"):
        sub = p.split("/")[0] if "/" in p else ""
        if not sub or sub in CQ_DROP or not p.endswith((".jsonl", ".json")): continue
        f = dl("m-a-p/COIG-CQIA", p, raw)
        for i, l in enumerate(open(f, encoding="utf-8")):
            if not l.strip(): continue
            r = json.loads(l); q = (r.get("instruction") or "") + ("\n" + r["input"] if r.get("input") else ""); a = r.get("output")
            if q.strip() and a: out.append((f"cqia_{sub}", f"{sub}{i}", [dict(role="user", content=q.strip()), dict(role="assistant", content=a.strip())]))
    return out


def main():
    out = sys.argv[1]; raw = f"{out}/raw"; os.makedirs(raw, exist_ok=True)
    import decontam as D
    z = np.load(os.environ.get("IDX", "/opt/fd1t_e/decon/master_index13.npz")); D.S.grams, D.S.bench, D.S.names = z["grams"], z["bench"], z["names"]
    st = collections.Counter(); seen = set(); keep = []; refusals = []; cache = {}
    for src_fn in (oasst2, mxode, cqia):
        for src, i, msgs in src_fn(raw):
            st[f"in_{src}"] += 1
            if any(not (m.get("content") or "").strip() for m in msgs): st["empty"] += 1; continue
            if any(m["role"] == "assistant" and len(m["content"]) > 2000 for m in msgs): st["long_reply"] += 1; continue
            allt = "\n".join(m["content"] for m in msgs)
            if SPECIAL.search(allt): st["special"] += 1; continue
            if any(m["role"] == "assistant" and IDENT.search(m["content"]) for m in msgs): st["identity"] += 1; continue
            if len(CJK.findall(allt)) < 0.3 * len(allt.replace(" ", "")): st["not_zh"] += 1; continue
            h = hashlib.md5(" ".join(msgs[0]["content"].split()).encode()).hexdigest()
            if h in seen: st["dup_prompt"] += 1; continue
            seen.add(h)
            g, w = D.grams(allt, cache)
            if len(g):
                pos = np.searchsorted(D.S.grams, g); pos[pos >= len(D.S.grams)] = 0; m = D.S.grams[pos] == g
                if m.any():
                    bn = D.S.names[D.S.bench[pos[m]]]
                    if sum(1 for x in bn if not str(x).startswith(("vs_lm_", "vs_probes_eot_doc"))) >= 1: st["decon"] += 1; continue
            row = dict(id=f"{src}:{i}", messages=msgs, source=src, lang="zh", text="\n\n".join(f"{m['role']}: {m['content']}" for m in msgs))
            (refusals if any(m["role"] == "assistant" and REFUSE.search(m["content"]) for m in msgs) else keep).append(row)
    rng = random.Random(0); cap = int(0.05 * len(keep)); rng.shuffle(refusals); st["refusal_total"] = len(refusals); keep += refusals[:cap]; st["refusal_kept"] = min(cap, len(refusals))
    rng.shuffle(keep); fo = zstd.ZstdCompressor(level=6).stream_writer(open(f"{out}/zh_chat.jsonl.zst", "wb"))
    for r in keep:
        fo.write((json.dumps(r, ensure_ascii=False) + "\n").encode()); st[f"kept_{r['source']}"] += 1
    fo.close(); st["kept"] = len(keep); st["chars"] = sum(len(r["text"]) for r in keep)
    st["dropped_subsets"] = dict(mxode=MX_DROP, cqia=CQ_DROP)
    json.dump(st, open(f"{out}/stats.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
