#!/usr/bin/env python3
"""instruct_to_clean.py - high-quality instruction datasets -> clean/chat/<source>/part-NNNN.jsonl.zst (+ .fdone)  (main, 2026-12-02)

 . Lesson B4 (chat share was capped at 0.4% by
0.88B unique tokens). Same record format and core rules as chat_to_clean.py (roles, identity claims, special strings, language, exact dedup),
then decon + sig + dedup_group chat + build_reels chat. Differences, per source (ADAPT below):
  * a per-source adapter turns the row into messages and may reject it (reasoning traces, failed tests, low ratings, wrong language ...)
  * --max-reply: maths/code sources may use up to 3000 characters (lesson A3: >3500 is dropped everywhere; no long chains of thought)
  * --allow-code: fenced code is allowed only when the reply is code-dominant (fenced code >= 55% of the reply and <= 700 characters of
    prose around it): lesson C4, chat-style explained code cut Saga HumanEval 36 -> 28, so no tutorials, only solutions
  * no reasoning traces at all: <think>, "reasoning on" rows and replies with self-talk markers ("Wait,", "Hmm,", "Let me re-check") are dropped
usage: instruct_to_clean.py --source NAME --adapter ADAPTER --lang en|zh|mix --license L --out DIR [--max-reply 2000] [--allow-code] [--max N] IN...
"""
import argparse, glob, hashlib, io, json, os, random, re, sys, unicodedata
import zstandard as zstd

IDENT = re.compile(r"\b(ChatGPT|GPT-?4o?|GPT-?3\.5|OpenAI|Claude|Anthropic|Tulu|Allen Institute|AI2|Qwen|Llama|Meta AI|Gemini|Bard|Mistral|Nemotron|NVIDIA AI|DeepSeek|SmolLM)\b"
                   r"|通义千问|文心一言|ChatGLM|智谱|百川|讯飞星火|深度求索|我是一个(?:由|人工智能)|作为一个(?:AI|人工智能)(?:语言)?模型|As an AI(?: language)? model|As a language model|language model AI|I am an AI (?:assistant|language model)", re.I)
SPECIAL = re.compile(r"<\|[a-zA-Z_0-9]+\|>")
COT = re.compile(r"<think>|</think>|<\|begin_of_thought\|>|\bWait,|\bHmm,|\bLet me re-?check\b|\bLet me double-?check\b|\bActually, wait\b|等等，|让我再检查", re.I)
OUTLINE = re.compile(r"请您看看以下内容是否符合您的预期|我会先列出一些基本(?:的)?(?:设定|情节|框架)")   # R1 "story outline instead of a story" template
ONECHAR = re.compile(r"^[-*•]?\s*[A-Za-z0-9\u4e00-\u9fff:,.]?\s*$")


def char_split(t):                                     # >= 8 consecutive lines of at most one character: a word split letter by letter
    run = best = 0                                     # (Nemotron stem: 15% of rows have their answer options mangled this way)
    for l in t.split("\n"):
        st = l.strip()
        if st in ("\\[", "\\]", "$$"): run = 0; continue
        if not st: continue
        run = run + 1 if ONECHAR.match(l) else 0; best = max(best, run)
    return best >= 8


FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def canon_hash(text):
    c = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()
    return int.from_bytes(hashlib.blake2b(c.encode("utf-8", "replace"), digest_size=8).digest(), "little")


def lang_ok(text, lang):
    t = re.sub(r"\s", "", text)
    if not t: return False
    cjk = sum(1 for ch in t if "一" <= ch <= "鿿") / len(t)
    if lang == "zh": return cjk >= 0.30
    letters = [ch for ch in t if ch.isalpha()]
    en = bool(letters) and sum(1 for ch in letters if ch.isascii()) / len(letters) >= 0.60
    return en or (lang == "mix" and cjk >= 0.30)


def code_dominant(r):
    code = "".join(FENCE.findall(r)); prose = FENCE.sub("", r)
    return len(code) >= 0.55 * len(r) and len(prose.strip()) <= 700


def clean_conv(msgs, a, why):
    out = []
    for x in msgs:
        role = x.get("role") or x.get("from"); c = (x.get("content") or x.get("value") or "").strip()
        role = {"human": "user", "gpt": "assistant", "bot": "assistant", "prompter": "user"}.get(role, role)
        if role not in ("system", "user", "assistant") or not c: why("bad_turn"); return None
        if SPECIAL.search(c): why("special"); return None
        if char_split(c): why("char_split"); return None
        if role == "assistant":
            if len(c) > a.max_reply: why("too_long"); break
            if COT.search(c): why("cot"); break
            if IDENT.search(c): why("identity"); break
            if OUTLINE.search(c): why("outline_template"); break
            if "```" in c and not (a.allow_code and code_dominant(c)): why("code_fence"); break
        out.append({"role": role, "content": c})
    while out and out[-1]["role"] != "assistant": out.pop()
    return out if any(m["role"] == "assistant" for m in out) and any(m["role"] == "user" for m in out) else None


# ---- adapters: row -> (messages, subset) or (None, reason) ----
def _msgs(r):
    m = r.get("messages") or r.get("conversations")
    return json.loads(m) if isinstance(m, str) else m


def ad_messages(r):
    return _msgs(r), str(r.get("source") or r.get("category") or "")


def ad_nemotron(r):                                   # Nemotron post-training: keep only rows generated with reasoning off
    if str(r.get("reasoning", "off")).lower() not in ("off", "false", "0", ""): return None, "reasoning_on"
    m = _msgs(r)
    if m is None and r.get("input") is not None:
        inp = r["input"]; inp = inp if isinstance(inp, list) else [dict(role="user", content=inp)]
        m = [x for x in inp if x.get("role") != "system" or "detailed thinking off" not in (x.get("content") or "")] + [dict(role="assistant", content=r.get("output") or "")]
    m = [x for x in (m or []) if not (x.get("role") == "system" and "thinking" in (x.get("content") or "").lower())]
    return m, str(r.get("category") or r.get("generator") or "")


def ad_openmath2(r):                                  # OpenMathInstruct-2: problem + generated_solution
    return [dict(role="user", content=r["problem"]), dict(role="assistant", content=r["generated_solution"])], str(r.get("problem_source") or "")


def ad_opencode(r):                                   # OpenCodeInstruct: only solutions that pass all of their unit tests
    if float(r.get("average_test_score") or 0) < 1.0: return None, "tests_failed"   # every unit test passes
    return [dict(role="user", content=r["input"]), dict(role="assistant", content=r["output"])], str(r.get("domain") or r.get("generation_algorithm") or "")


def ad_inst_resp(r):                                  # instruction / response style (self-oss-instruct, opc-sft)
    q = r.get("instruction") or r.get("prompt") or r.get("question"); ans = r.get("response") or r.get("output") or r.get("answer")
    if r.get("input"): q = f"{q}\n\n{r['input']}"
    ans = re.sub(r"^Here is the code to solve this problem:\s*", "", ans or "")   # opc educational_instruct: same preface on 100% of replies
    return ([dict(role="user", content=q or ""), dict(role="assistant", content=ans or "")], str(r.get("tag") or r.get("source") or ""))


def ad_aya(r):                                        # human-written: Chinese only (2026-12-02 audit: the English part is noisy, e.g. memes as answers)
    if r.get("language") not in ("Simplified Chinese", "Chinese"): return None, "aya_lang"
    return [dict(role="user", content=r["inputs"]), dict(role="assistant", content=r["targets"])], str(r.get("language"))


REFUSAL = re.compile(r"^\s*(I'm sorry|I am sorry|Sorry, |I can't|I cannot|I can’t|I won't|抱歉|对不起|很抱歉|我不能|我无法)", re.I)


def ad_nemo_final(r):                                 # Nemotron v1: reasoning "off" rows as is; "on" rows keep ONLY the final answer after </think>
    m = _msgs(r)
    m = [dict(role=x.get("role"), content=x.get("content") or "") for x in (m or []) if x.get("role") != "system"]
    if not m or m[-1]["role"] != "assistant": return None, "nemo_structure"
    if str(r.get("reasoning", "off")).lower() == "on":
        c = m[-1]["content"]
        if "</think>" not in c: return None, "nemo_no_final"
        m[-1]["content"] = c.split("</think>", 1)[1].strip()
    if REFUSAL.search(m[-1]["content"]) and random.random() > 0.1: return None, "refusal_cap"
    return m, f"{r.get('category')}/{r.get('generator')}"


def ad_dolly(r):                                      # databricks-dolly-15k (human-written)
    q = r["instruction"] + (f"\n\n{r['context']}" if r.get("context") else "")
    return [dict(role="user", content=q), dict(role="assistant", content=r["response"])], str(r.get("category"))


def ad_oasst_thread(r):                               # rows made by oasst_threads.py: {"messages": [...], "lang": ...}
    return r["messages"], str(r.get("lang"))



def ad_zh_r1(r):                                      # Congliu/Chinese-DeepSeek-R1-Distill-data-110k: final answer only (never reasoning_content)
    return [dict(role="user", content=r["input"]), dict(role="assistant", content=(r.get("content") or "").strip())], str(r.get("repo_name") or "")


def ad_csg(r):                                        # OpenCSG/smoltalk-chinese: only conversations rated >= 4
    try: sc = float(r.get("score") or 0)
    except ValueError: sc = 0
    if sc < 4: return None, "low_score"
    return _msgs(r), str(r.get("classify") or "")


def ad_prompt_response(r):                            # Mxode/Chinese-Reasoning-Distil-Data: final response only (never "reasoning")
    return [dict(role="user", content=r["prompt"]), dict(role="assistant", content=(r.get("response") or "").strip())], ""


ADAPT = dict(messages=ad_messages, nemotron=ad_nemotron, openmath2=ad_openmath2, opencode=ad_opencode, inst_resp=ad_inst_resp, aya=ad_aya, nemo_final=ad_nemo_final, dolly=ad_dolly, oasst=ad_oasst_thread, zh_r1=ad_zh_r1, csg=ad_csg, prompt_response=ad_prompt_response)


def records(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=4096):
            yield from b.to_pylist()
        return
    fh = open(path, "rb")
    rd = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8") if path.endswith(".zst") else io.TextIOWrapper(fh, encoding="utf-8")
    for line in rd:
        if line.strip(): yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--lang", required=True)
    ap.add_argument("--license", required=True); ap.add_argument("--out", required=True); ap.add_argument("--part-docs", type=int, default=100000)
    ap.add_argument("--max-reply", type=int, default=2000); ap.add_argument("--allow-code", action="store_true"); ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--sample", type=float, default=1.0, help="keep each input row with this probability (before rules)"); ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(); random.seed(20261202); os.makedirs(a.out, exist_ok=True); fn = ADAPT[a.adapter]
    seen, st, part, n_in_part = set(), dict(read=0, kept=0, drop={}, subsets={}), 0, 0

    def why(k): st["drop"][k] = st["drop"].get(k, 0) + 1

    def open_part():
        p = f"{a.out}/part-{part:04d}.jsonl.zst"; f = open(p + ".tmp", "wb"); return p, f, zstd.ZstdCompressor(level=6).stream_writer(f)

    cur, fh, w = open_part(); done = False
    for pat in a.inputs:
        for inp in sorted(glob.glob(pat)) or [pat]:
            for r in records(inp):
                st["read"] += 1
                if a.sample < 1.0 and random.random() > a.sample: why("sampled_out"); continue
                try: m, sub = fn(r)
                except Exception as e: why("adapter_error"); continue
                if m is None: why(sub); continue
                m = clean_conv(m, a, why)
                if not m: continue
                text = "\n\n".join(f"[{x['role']}]\n{x['content']}" for x in m)
                if not lang_ok(text, a.lang): why("lang"); continue
                h = canon_hash(text)
                if h in seen: why("exact_dup"); continue
                seen.add(h); st["subsets"][sub[:40]] = st["subsets"].get(sub[:40], 0) + 1
                rid = str(r.get("id") or r.get("uuid") or st["read"])
                rec = dict(id=f"{a.source}:{hashlib.sha1((rid + text[:200]).encode()).hexdigest()[:16]}", text=text, source=a.source, group="chat",
                           lang=a.lang, license=a.license, meta=dict(messages=m, subset=sub), qf=dict(h64=f"{h:016x}"))
                w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")); st["kept"] += 1; n_in_part += 1
                if n_in_part >= a.part_docs:
                    w.close(); fh.close(); os.replace(cur + ".tmp", cur); open(cur + ".fdone", "w").write("ok\n")
                    part += 1; n_in_part = 0; cur, fh, w = open_part()
                if a.max and st["kept"] >= a.max: done = True; break
            if done: break
        if done: break
    w.close(); fh.close()
    if n_in_part: os.replace(cur + ".tmp", cur); open(cur + ".fdone", "w").write("ok\n")
    else: os.remove(cur + ".tmp")
    json.dump(st, open(f"{a.out}/CHAT_STATS.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(st, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
