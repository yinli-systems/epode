#!/usr/bin/env python3
"""build_chat_slice.py IN_DIR OUT_DIR - Tulu-3 SFT -> final-chat-format slice for s1 (0.5%) / s2 (4%) / s3 (5%).
Rules (memory lessons: no KodCode-style chat code, concise replies, END token trained, no wrong identity):
  * subsets EXCLUDED: code (evol_codealpaca, personahub_code), tool-integrated maths (numinamath_tir), long maths regen (personahub_math_v5,
    interm_algebra), hard-coded identity rows (tulu_hard_coded*)
  * every assistant reply <= 2000 chars; <= 8 messages; no empty turns; roles user/assistant(/system first)
  * aya subset: only zh / en conversations (script check)
  * drop if any turn contains literal special-token strings, or the assistant claims another identity (ChatGPT / OpenAI / Tulu / AI2 / GPT-4 ...)
  * exact dedup on the first user turn
Output: OUT_DIR/part-000.jsonl.zst rows {"id","messages","source","lang"} + a "text" rendering (for decontam / dedup only); stats.json.
"""
import sys, os, glob, io, json, re, hashlib, collections
import zstandard as zstd
EXCL = ("evol_codealpaca", "personahub_code", "numinamath_tir", "personahub_math_v5", "interm_algebra", "tulu_hard_coded")
SPECIAL = re.compile(r"<\|[a-z_/0-9]+\|>|<\|endoftext\|>|<\|im_(start|end)\|>")
IDENT = re.compile(r"(?i)(I am|I'm|as) (an AI )?(language model )?(developed|created|trained|made) by (OpenAI|AI2|the Allen Institute|Anthropic|Google|Meta)|\bChatGPT\b|\bGPT-4\b|\bTulu\b|\bOLMo\b|我是(ChatGPT|通义|文心|Kimi)")
HAN = re.compile(r"[一-鿿]"); LAT = re.compile(r"[A-Za-z]")


def lang_of(text):
    h = len(HAN.findall(text[:3000])); l = len(LAT.findall(text[:3000]))
    if h > 0.3 * (h + l): return "zh"
    nonascii = sum(1 for c in text[:3000] if ord(c) > 127 and not HAN.match(c))
    return "en" if nonascii < 0.05 * max(1, len(text[:3000])) else "other"


def main():
    ind, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); st = collections.Counter(); seen = set()
    fo = zstd.ZstdCompressor(level=6).stream_writer(open(f"{out}/part-000.jsonl.zst", "wb"))
    for f in sorted(glob.glob(f"{ind}/part-*.jsonl.zst")):
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            r = json.loads(l); src = (r.get("meta") or {}).get("source") or ""; msgs = (r.get("meta") or {}).get("messages") or []; st["in"] += 1
            if any(x in src for x in EXCL): st["excluded_subset"] += 1; continue
            if not msgs or len(msgs) > 8: st["turns"] += 1; continue
            roles = [m.get("role") for m in msgs]
            if roles[0] == "system": roles = roles[1:]
            if not roles or roles[0] != "user" or roles[-1] != "assistant" or any(a == b for a, b in zip(roles, roles[1:])): st["roles"] += 1; continue
            if any(not (m.get("content") or "").strip() for m in msgs): st["empty"] += 1; continue
            if any(m["role"] == "assistant" and len(m["content"]) > 2000 for m in msgs): st["long_reply"] += 1; continue
            allt = "\n".join(m["content"] for m in msgs)
            if SPECIAL.search(allt): st["special_tokens"] += 1; continue
            if any(m["role"] == "assistant" and IDENT.search(m["content"]) for m in msgs): st["identity"] += 1; continue
            lg = lang_of(allt)
            if lg == "other": st["lang_other"] += 1; continue
            first = next(m["content"] for m in msgs if m["role"] == "user"); h = hashlib.md5(" ".join(first.lower().split()).encode()).hexdigest()
            if h in seen: st["dup_prompt"] += 1; continue
            seen.add(h)
            text = "\n\n".join(f"{m['role']}: {m['content'].strip()}" for m in msgs)
            fo.write((json.dumps(dict(id=r["id"], messages=[dict(role=m["role"], content=m["content"].strip()) for m in msgs], source=src, lang=lg, text=text), ensure_ascii=False) + "\n").encode())
            st["kept"] += 1; st[f"kept_{lg}"] += 1; st[f"src::{src.split('/')[-1]}"] += 1
    fo.close(); json.dump(st, open(f"{out}/stats.json", "w"), indent=1); print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
