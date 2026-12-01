#!/usr/bin/env python3
"""build_charlevel_ifcons.py - the 0.5% s1 "charlevel" (character-level instruction-constraint) group, via main.
Generator: code/synth/synth_ifcons500b.make500 (en 17 + zh 19 task types: upper/lower, no comma, word/char counts, letter counts,
paragraph/bullet/sentence counts, end phrase, quotes, JSON wrap, repeat-then-answer ...). Every reply is produced by code and re-checked
by an independent predicate (rows that fail are dropped) - verified synthetic data, concise by construction, one assistant turn ending in END.
Paragraphs (200-1500 chars) come from DECONTAMINATED text (decon/text/<g>/<s>/*.jsonl.zst with .cdone; held-out docs md5(id)%1000==7 are
skipped so no val text leaks into training). en: wiki_en, fineweb_edu_s4, nemotron_cc_v1_hq; zh: wiki_zh, cci4_zh_high, ultrafineweb_zh.
Output: clean-format shards {id, text, source:"ifcons_v1", group:"synth", lang,
meta:{messages, task}} -> /opt/fd1t/clean/synth/ifcons_v1/part-NNNN.jsonl.zst + .fdone; the existing post loop (newpod_post_loop3, group
synth) decontaminates + signs them, dedup_group synth + build_reels --domain ifcons then make the chunk (make_mix maps ifcons -> charlevel).
Caps: per task type <= 12% of rows; <= 3 paragraphs per source doc; same paragraph never used twice (blake2b of the paragraph).
  build_charlevel_ifcons.py --rows 3000000 [--zh-share 0.45] [--rows-per-shard 100000]"""
import argparse, collections, glob, hashlib, io, json, os, random, sys, time
import zstandard as zstd
sys.path.insert(0, "/opt/fd1t/code/synth"); sys.path.insert(0, "/opt/fd1t/code")
import synth_ifcons500b as G
R = "/opt/fd1t"
SRC = dict(en=[("en_ref", "wiki_en"), ("en_web", "fineweb_edu_s4"), ("en_web", "nemotron_cc_v1_hq")],
           zh=[("zh", "wiki_zh"), ("zh", "cci4_zh_high"), ("zh", "ultrafineweb_zh")])


def docs(lang, rnd):
    files = []
    for g, s in SRC[lang]:
        fs = [f for f in sorted(glob.glob(f"{R}/decon/text/{g}/{s}/part-*.jsonl.zst")) if os.path.exists(f + ".cdone")]
        rnd.shuffle(fs); files += fs[:40]
    rnd.shuffle(files)
    for f in files:
        try:
            for l in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8"):
                r = json.loads(l)
                if int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 1000 == 7: continue     # held-out doc: never used
                yield r["id"], r["text"]
        except Exception as e:
            print("skip", f, type(e).__name__, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=int, default=3_000_000); ap.add_argument("--zh-share", type=float, default=0.45)
    ap.add_argument("--rows-per-shard", type=int, default=100_000); ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", default=f"{R}/clean/synth/ifcons_v1"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); rnd = random.Random(a.seed); cap = collections.Counter(); seen = set(); shard = 0; n = 0; buf = []
    want = dict(zh=int(a.rows * a.zh_share), en=a.rows - int(a.rows * a.zh_share)); got = collections.Counter()
    def flush():
        nonlocal shard, buf
        if not buf: return
        p = f"{a.out}/part-{shard:04d}.jsonl.zst"
        with open(p + ".tmp", "wb") as fh:
            w = zstd.ZstdCompressor(level=6).stream_writer(fh)
            for x in buf: w.write((json.dumps(x, ensure_ascii=False) + "\n").encode())
            w.close()
        os.replace(p + ".tmp", p); open(p + ".fdone", "w").write(f"{len(buf)}\n"); shard += 1; buf = []
        print(time.strftime("%H:%M:%S"), "shard", shard, "rows", n, dict(got), flush=True)
    for lang in ("zh", "en"):
        for did, text in docs(lang, rnd):
            if got[lang] >= want[lang]: break
            paras = [x.strip() for x in text.split("\n") if 200 <= len(x.strip()) <= 1500][:3]
            for p in paras:
                h = hashlib.blake2b(p.encode(), digest_size=8).digest()
                if h in seen: continue
                x = G.make500(p, rnd, lang)
                if not x: continue
                t = x["task"]["name"]
                if cap[t] >= 0.12 * a.rows: continue
                seen.add(h); cap[t] += 1; got[lang] += 1; n += 1
                buf.append(dict(id=f"ifcons_v1:{lang}:{n}", text=f"[user]\n{x['q']}\n\n[assistant]\n{x['a']}", source="ifcons_v1", group="synth", lang=lang,
                                meta=dict(messages=[dict(role="user", content=x["q"]), dict(role="assistant", content=x["a"])], task=x["task"], para_of=did)))
                if len(buf) >= a.rows_per_shard: flush()
    flush()
    json.dump(dict(rows=n, by_lang=got, by_task=cap, created_utc=time.strftime("%FT%TZ", time.gmtime())), open(f"{a.out}/BUILD.json", "w"), indent=1)
    print("IFCONS_DONE", n, dict(got))


if __name__ == "__main__":
    main()
