"""pick_report_samples.py DIR - 20 representative records (slice x lang x diverse families/tasks) as Markdown for the report"""
import glob, io, json, random, sys
import zstandard as zstd
rng = random.Random(20261201); want = []
plan = [("fmt_follow", "en", f) for f in ("boxed", "json", "letter", "label", "md_table", "c_lower", "code_block")] + \
       [("fmt_follow", "zh", f) for f in ("answer_line", "list", "steps_then_answer", "c_prefix")] + \
       [("concise_reason", "en", f) for f in ("boxed", "answer_line", "explain_n", "tags", "answer_is")] + \
       [("concise_reason", "zh", f) for f in ("boxed", "answer_line", "answer_is", "json")]
got = {}
for s in ("fmt_follow", "concise_reason"):
    for f in sorted(glob.glob(f"{sys.argv[1]}/{s}/part-*.jsonl.zst"))[:3]:
        for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
            if rng.random() > 0.02: continue
            r = json.loads(l); m = r["meta"]
            k = (s, r["lang"], m["fam"])
            if k in plan and k not in got and len(r["text"]) < 1800 and (m["turns"] == 1 or k[2] == "json"):
                if k[0] == "concise_reason" and k[1] == "en" and k[2] == "boxed" and not m.get("budget"): continue
                got[k] = r
for k in plan:
    r = got.get(k)
    if not r: continue
    m = r["meta"]
    print(f"**{k[0]} · {k[1]} · {m['fam_key']} · {m['task']} · {m['variant']}" + (f" · 预算 {m['budget']}" if m.get("budget") else "") + "**\n")
    print("```text\n" + r["text"] + "\n```\n")
