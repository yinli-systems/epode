#!/usr/bin/env python3
"""multiturn_if.py - verified multi-turn instruction-persistence data ( 2026-11-30).

Takes real multi-turn conversations already cleaned by chat_to_clean.py (clean/chat/<src>/part-*.jsonl.zst, meta.messages) and
adds a FORMAT constraint that must hold for EVERY later assistant turn; the replies are transformed by code so the constraint
holds, then a separate checker verifies every assistant turn (rows failing the check are dropped). With probability 0.3 the
user CHANGES the constraint in a later turn ("from now on ...") and the replies switch from that turn on: the model learns to
keep - and to update - conversation-level rules. Content of the replies is the original (real) content.

Constraints (en / zh):
  end_phrase   every reply ends with an exact phrase          prefix      every reply starts with an exact prefix
  json         every reply is {"reply": "..."} / {"回答": "..."}   quotes      every reply wrapped in double quotes
  lowercase    (en) every reply in lowercase                   upper_head  (en) first line of every reply in CAPITALS
  no_commas    no commas at all (',' -> ';', '，' -> '；')       signoff     every reply ends with a sign-off line
usage: multiturn_if.py --out clean/chat/chat_ifmulti --max 200000 IN_GLOB [IN_GLOB ...]
"""
import argparse, glob, hashlib, io, json, os, random, re, sys, unicodedata
import zstandard as zstd

END_EN = ["Is there anything else I can help with?", "Hope this helps!", "Let me know if you have more questions.", "That is all for now."]
END_ZH = ["还有什么可以帮你的吗？", "希望对你有帮助！", "以上就是我的回答。", "如有其他问题，欢迎继续提问。"]
PRE_EN = ["Answer:", "Sure!", "Here is my reply:", "Response:"]
PRE_ZH = ["回答：", "好的！", "我的回复如下：", "答："]
SIGN_EN = ["-- Your assistant", "Best regards, Assistant", "(end of reply)"]
SIGN_ZH = ["——你的助手", "此致，助手", "（回复完毕）"]


def make(kind, lang, rng):
    if kind == "end_phrase":
        p = rng.choice(END_ZH if lang == "zh" else END_EN)
        ins = f"请在你接下来的每一条回复的最后都加上这句话：“{p}”" if lang == "zh" else f'From now on, end every reply with the exact sentence "{p}"'
        return ins, (lambda r: r.rstrip() + ("\n\n" if lang == "en" else "\n") + p), (lambda r: r.rstrip().endswith(p))
    if kind == "prefix":
        p = rng.choice(PRE_ZH if lang == "zh" else PRE_EN)
        ins = f"之后每一条回复都必须以“{p}”开头。" if lang == "zh" else f'Start each of your replies with "{p}"'
        return ins, (lambda r: p + (" " if lang == "en" else "") + r.lstrip()), (lambda r: r.startswith(p))
    if kind == "json":
        key = "回答" if lang == "zh" else "reply"
        ins = f'接下来请把每一条回复都写成 JSON 格式：{{"{key}": "..."}}，不要输出 JSON 以外的内容。' if lang == "zh" else \
            f'For the rest of this conversation, format every reply as JSON of the form {{"{key}": "..."}} and output nothing outside the JSON.'

        def chk(r):
            try:
                o = json.loads(r); return isinstance(o, dict) and list(o) == [key] and isinstance(o[key], str)
            except Exception:
                return False
        return ins, (lambda r: json.dumps({key: r}, ensure_ascii=False)), chk
    if kind == "quotes":
        ins = "请把你之后的每一条回复整体用双引号括起来。" if lang == "zh" else "Wrap each of your replies in double quotation marks."
        return ins, (lambda r: '"' + r.strip() + '"'), (lambda r: r.startswith('"') and r.endswith('"'))
    if kind == "lowercase":
        ins = "Please write all of your replies in lowercase letters only, no capital letters."
        return ins, (lambda r: r.lower()), (lambda r: r == r.lower())
    if kind == "upper_head":
        ins = "In every reply, write the first line entirely in capital letters."
        def tf(r):
            ls = r.split("\n"); ls[0] = ls[0].upper(); return "\n".join(ls)
        return ins, tf, (lambda r: r.split("\n")[0] == r.split("\n")[0].upper())
    if kind == "no_commas":
        ins = "接下来的回复中不要使用任何逗号。" if lang == "zh" else "Do not use any commas in your replies from now on."
        return ins, (lambda r: r.replace("，", "；").replace(",", ";")), (lambda r: "," not in r and "，" not in r)
    if kind == "signoff":
        p = rng.choice(SIGN_ZH if lang == "zh" else SIGN_EN)
        ins = f"每条回复的最后一行都写上“{p}”。" if lang == "zh" else f'Sign off every reply with a final line that reads "{p}"'
        return ins, (lambda r: r.rstrip() + "\n" + p), (lambda r: r.rstrip().split("\n")[-1] == p)
    raise KeyError(kind)


KINDS_EN = ["end_phrase", "prefix", "json", "quotes", "lowercase", "upper_head", "no_commas", "signoff"]
KINDS_ZH = ["end_phrase", "prefix", "json", "quotes", "no_commas", "signoff"]


def canon_hash(text):
    c = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return int.from_bytes(hashlib.blake2b(c.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def convert(m, lang, rng):
    n_asst = sum(1 for x in m if x["role"] == "assistant")
    if n_asst < 2 or any(x["role"] == "system" for x in m): return None
    kinds = KINDS_ZH if lang == "zh" else KINDS_EN
    k1 = rng.choice(kinds); ins1, tf, ck = make(k1, lang, rng)
    switch_at = None
    if rng.random() < 0.3 and n_asst >= 3:
        switch_at = rng.randrange(2, n_asst)                    # index of the assistant turn where the new rule starts
        k2 = rng.choice([k for k in kinds if k != k1]); ins2, tf2, ck2 = make(k2, lang, rng)
    out, ai, first_user = [], 0, True
    for x in m:
        c = x["content"]
        if x["role"] == "user":
            if first_user:
                c = (ins1 + "\n\n" + c) if rng.random() < 0.5 else (c + "\n\n" + ins1); first_user = False
            elif switch_at is not None and ai == switch_at:
                c = c + "\n\n" + (ins2.replace("接下来", "从现在开始，改为") if lang == "zh" else "Change of rule: " + ins2[0].lower() + ins2[1:])
            out.append({"role": "user", "content": c})
        else:
            f, chk = (tf2, ck2) if (switch_at is not None and ai >= switch_at) else (tf, ck)
            r = f(c)
            if not chk(r): return None
            out.append({"role": "assistant", "content": r}); ai += 1
    return out, k1 + ("->" + k2 if switch_at is not None else "")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=200000)
    ap.add_argument("--part-docs", type=int, default=50000); ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(); rng = random.Random(20261130); os.makedirs(a.out, exist_ok=True)
    files = sorted(f for g in a.inputs for f in glob.glob(g)); rng.shuffle(files)
    st = dict(read=0, kept=0, kinds={}); part = 0; n = 0; seen = set()
    fh = open(f"{a.out}/part-{part:04d}.jsonl.zst.tmp", "wb"); w = zstd.ZstdCompressor(level=6).stream_writer(fh)
    for f in files:
        for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            r = json.loads(line); st["read"] += 1
            m = (r.get("meta") or {}).get("messages"); lang = r.get("lang", "en")
            res = convert(m or [], lang, rng)
            if not res: continue
            msgs, kind = res
            text = "\n\n".join(f"[{x['role']}]\n{x['content']}" for x in msgs); h = canon_hash(text)
            if h in seen: continue
            seen.add(h); st["kinds"][kind] = st["kinds"].get(kind, 0) + 1
            rec = dict(id=f"chat_ifmulti:{hashlib.sha1(text[:400].encode()).hexdigest()[:16]}", text=text, source="chat_ifmulti", group="chat",
                       lang=lang, license="derived from " + r.get("source", "?") + " (" + r.get("license", "?") + ")",
                       meta=dict(messages=msgs, subset=kind, verified=True), qf=dict(h64=f"{h:016x}"))
            w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode()); st["kept"] += 1; n += 1
            if n >= a.part_docs:
                w.close(); fh.close(); p = f"{a.out}/part-{part:04d}.jsonl.zst"; os.replace(p + ".tmp", p); open(p + ".fdone", "w").write("ok\n")
                part += 1; n = 0; fh = open(f"{a.out}/part-{part:04d}.jsonl.zst.tmp", "wb"); w = zstd.ZstdCompressor(level=6).stream_writer(fh)
            if st["kept"] >= a.max: break
        if st["kept"] >= a.max: break
    w.close(); fh.close(); p = f"{a.out}/part-{part:04d}.jsonl.zst"
    if n: os.replace(p + ".tmp", p); open(p + ".fdone", "w").write("ok\n")
    else: os.remove(p + ".tmp")
    json.dump(st, open(f"{a.out}/STATS.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
