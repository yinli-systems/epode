#!/usr/bin/env python3
"""chat_to_clean.py - conversation datasets -> clean/chat/<source>/part-NNNN.jsonl.zst (+ .fdone), ready for decontam/sig/dedup/reels.
(, 2026-11-30.)  Bypasses filter_docs (its prose rules are wrong for chat) and applies chat-specific rules instead.

Record written: {id, text, source, group:"chat", lang, license,
                 meta:{messages:[{role, content}]}, qf:{h64}}   -> build_reels encodes meta.messages as EOT <|user|> ... <|assistant|> ... END
Per conversation (all must hold):
  * roles only system/user/assistant, >= 1 assistant turn, every turn non-empty
  * no assistant reply > MAX_REPLY chars (conversation is cut before the first over-long assistant turn; dropped if nothing is left)
  * no fenced code (```) in replies (chat-style explained code hurt HumanEval before), no <think> / long-CoT markers
  * no model self-identity claims (ChatGPT / GPT-4 / OpenAI / Claude / Anthropic / Tulu / AI2 / Qwen / 通义 / 文心 / ...)
  * language: en sources need >= 60% ASCII letters among letters; zh sources need >= 30% CJK among non-space chars
  * no literal special-token strings (<|...|>)
  * exact prompt+reply dedup inside the run
  * per-subset caps (CAPS) and a safety/refusal share cap (SAFETY_SUBSETS kept with probability SAFETY_KEEP)
usage: chat_to_clean.py --source NAME --lang en|zh --license L --out /opt/fd1t/clean/chat/NAME  IN [IN ...]
       IN = .jsonl / .jsonl.zst with {"messages": [...]} (or "conversations") or .parquet (columns messages/conversations)
"""
import argparse, glob, hashlib, io, json, os, random, re, sys, unicodedata
import zstandard as zstd

MAX_REPLY = 2000
IDENT = re.compile(r"\b(ChatGPT|GPT-?4|GPT-?3\.5|OpenAI|Claude|Anthropic|Tulu|Allen Institute|AI2|Qwen|Llama|Meta AI|Gemini|Bard|Mistral)\b"
                   r"|通义千问|文心一言|ChatGLM|智谱|百川|讯飞星火|我是一个(?:由|人工智能)|作为一个(?:AI|人工智能)语言模型|As an AI language model", re.I)
SPECIAL = re.compile(r"<\|[a-zA-Z_0-9]+\|>")
COT = re.compile(r"<think>|</think>|<\|begin_of_thought\|>|Let me think step by step about this carefully", re.I)
SAFETY_SUBSETS = ("wildjailbreak", "wildguard", "coconot")
SAFETY_KEEP = 0.2
CAPS = {  # source-id prefix -> max conversations kept (zh mix is dominated by a few huge subsets)
    "mxode_firefly": 150000, "mxode_chinese-medical": 60000, "mxode_industryinstruction": 100000, "mxode_magpie": 300000,
    "mxode_infinity-instruct": 250000, "mxode_stem_zh": 120000, "mxode_disc-law": 25000, "mxode_neo_sft_phase2": 52157,
    "tulu-3-sft-personas-math-grade": 30000, "tulu_v3.9_open_math_2_gsm8k_50k": 25000, "tulu_v3.9_aya_100k": 15000,
}


def canon_hash(text):
    c = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return int.from_bytes(hashlib.blake2b(c.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def lang_ok(text, lang):
    t = re.sub(r"\s", "", text)
    if not t: return False
    if lang == "zh":
        return sum(1 for ch in t if "一" <= ch <= "鿿") / len(t) >= 0.30
    letters = [ch for ch in t if ch.isalpha()]
    return bool(letters) and sum(1 for ch in letters if ch.isascii()) / len(letters) >= 0.60


def clean_conv(msgs):
    out = []
    for x in msgs:
        role = x.get("role") or x.get("from"); c = (x.get("content") or x.get("value") or "").strip()
        role = {"human": "user", "gpt": "assistant", "bot": "assistant"}.get(role, role)
        if role not in ("system", "user", "assistant") or not c: return None
        if role == "assistant":
            if len(c) > MAX_REPLY or "```" in c or COT.search(c) or IDENT.search(c): break
        if SPECIAL.search(c): return None
        out.append({"role": role, "content": c})
    while out and out[-1]["role"] != "assistant": out.pop()
    return out if any(m["role"] == "assistant" for m in out) else None


def records(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        cols = t.column_names
        for row in t.to_pylist():
            yield row
        return
    fh = open(path, "rb")
    rd = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8") if path.endswith(".zst") else io.TextIOWrapper(fh, encoding="utf-8")
    for line in rd:
        if line.strip(): yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--lang", required=True)
    ap.add_argument("--license", required=True); ap.add_argument("--out", required=True); ap.add_argument("--part-docs", type=int, default=100000)
    ap.add_argument("--subset-field", default=""); ap.add_argument("--group", default="chat"); ap.add_argument("--max", type=int, default=0); ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(); random.seed(20261130); os.makedirs(a.out, exist_ok=True)
    seen, cnt, st, part, n_in_part, w, fh = set(), {}, dict(read=0, kept=0, drop={}), 0, 0, None, None

    def drop(k): st["drop"][k] = st["drop"].get(k, 0) + 1

    def open_part():
        nonlocal w, fh
        p = f"{a.out}/part-{part:04d}.jsonl.zst"; fh = open(p + ".tmp", "wb"); w = zstd.ZstdCompressor(level=6).stream_writer(fh); return p

    cur = open_part()
    for pat in a.inputs:
      for inp in sorted(glob.glob(pat)) or [pat]:
        for r in records(inp):
            st["read"] += 1
            rid = str(r.get("id") or r.get("prompt_id") or st["read"]); sub = r.get(a.subset_field) if a.subset_field else (r.get("source") or rid.split(":")[0])
            sub = str(sub or "")
            key = next((k for k in CAPS if k in sub or rid.startswith(k)), None)
            if key and cnt.get(key, 0) >= CAPS[key]: drop("cap:" + key); continue
            if any(s in sub or s in rid for s in SAFETY_SUBSETS) and random.random() > SAFETY_KEEP: drop("safety_cap"); continue
            m = r.get("messages") or r.get("conversations")
            if isinstance(m, str): m = json.loads(m)
            m = clean_conv(m or [])
            if not m: drop("rules"); continue
            text = "\n\n".join(f"[{x['role']}]\n{x['content']}" for x in m)
            if not lang_ok(text, a.lang): drop("lang"); continue
            h = canon_hash(text)
            if h in seen: drop("exact_dup"); continue
            seen.add(h)
            if key: cnt[key] = cnt.get(key, 0) + 1
            rec = dict(id=f"{a.source}:{hashlib.sha1((rid + text[:200]).encode()).hexdigest()[:16]}", text=text, source=a.source, group=a.group,
                       lang=a.lang, license=a.license, meta=dict(messages=m, subset=sub), qf=dict(h64=f"{h:016x}"))
            w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")); st["kept"] += 1; n_in_part += 1
            if n_in_part >= a.part_docs:
                w.close(); fh.close(); os.replace(cur + ".tmp", cur); open(cur + ".fdone", "w").write("ok\n")
                part += 1; n_in_part = 0; cur = open_part()
            if a.max and st["kept"] >= a.max: break
    w.close(); fh.close()
    if n_in_part: os.replace(cur + ".tmp", cur); open(cur + ".fdone", "w").write("ok\n")
    else: os.remove(cur + ".tmp")
    st["caps_used"] = cnt; json.dump(st, open(f"{a.out}/CHAT_STATS.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
