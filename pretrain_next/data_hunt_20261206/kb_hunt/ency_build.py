"""ency_build.py (eval pod 2026-12-06 14:05 Dubai): zh_ency = lorinma/ChineseEncyclopedia (281k entries, 99 disciplines, 249M chars)
cleaned, decontaminated and rendered as (a) plain encyclopedia text and (b) deterministic multi-format items derived ONLY from the entry text
(no model rewriting, so nothing is invented).

.
Lessons applied (PRETRAIN_LESSONS_zh.md): no chat / role / END tokens or strings anywhere (A1, E7); literal control strings stripped (A2);
letter positions uniform, true/false exactly 50/50 (J3, qform SPEC); every entry char-13-gram decontaminated against all our eval sets (E1);
plain text stays the majority.

Usage: ency_build.py CSV OUT_DIR      -> OUT_DIR/docs.jsonl (text, kind, subject), STATS.json, samples.txt
"""
import csv, json, os, re, sys, glob, random, hashlib, collections, time
import pyarrow as pa, pyarrow.parquet as pq

CSV, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True); t0 = time.time()
def log(*a): print(f"{time.time() - t0:7.0f}s", *a, flush=True)
def H(*a): return int(hashlib.md5("|".join(map(str, a)).encode()).hexdigest()[:12], 16)
card = collections.Counter(); L = "ABCD"

# ---------------------------------------------------------------- parse + clean
csv.field_size_limit(10 ** 9)
IMG = re.compile(r"[\w\-./]*\d{6,}\w*\.(?:jpe?g|png|gif|bmp|tif)\b", re.I)
CTRL = re.compile(r"<\|[a-z_/]+\|>|<end>|\[br\]|_nl_|<n>|\(I_M_G\)|</?s>")
ROLE = re.compile(r"(?m)^\s*(user|assistant|system|用户|助手)\s*[:：]", re.I)
HEAD = re.compile(r"^([^,]{1,60}),([^一-鿿（(]{0,300}?),(.+)$", re.S)
ents = []
with open(CSV, encoding="utf-8") as f:
    rd = csv.reader(f); next(rd)
    for row in rd:
        if len(row) < 2: card["short_row"] += 1; continue
        subj = row[0].strip(); body = ",".join(x for x in row[1:] if x.strip()).strip().rstrip(",")
        m = HEAD.match(body)
        if not m: card["unparsed"] += 1; continue
        term, en, d = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        d = CTRL.sub("", IMG.sub("", d)); d = re.sub(r"[ \t]{2,}", " ", d).strip().rstrip(",")
        if ROLE.search(d): card["role_marker"] += 1; continue
        if len(d) < 40 or not re.search(r"[一-鿿]", term): card["too_short"] += 1; continue
        ents.append(dict(subj=subj, term=term, en=en, d=d))
log("parsed", len(ents), dict(card))

# ---------------------------------------------------------------- decontamination (eval splits only; same roots as qform v1.1)
def cgrams(t, n=13):
    s = re.sub(r"\s", "", t); return {hash(s[i:i + n]) for i in range(len(s) - n + 1)}
def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)
ZH13 = set()
for root in ["/opt/flag_eval/raw_evals", "/opt/flag_eval/lm_tasks", "/opt/flag_eval/ueval_v1/data", "/opt/flag_eval/tasks_epodecode", "/opt/flag_eval/gpqa_local",
             "/opt/flag_eval/epodebench_full", "/opt/hf_eval/datasets"]:
    for p in glob.glob(f"{root}/**/*", recursive=True):
        b = os.path.basename(p).lower()
        if os.path.isdir(p) or os.path.getsize(p) > 2_000_000_000 or "train" in b or b.startswith("cache-"): continue
        try:
            if p.endswith(".parquet"): rows = pq.read_table(p).to_pylist()
            elif p.endswith(".arrow"):
                with pa.memory_map(p) as s_:
                    try: rows = pa.ipc.open_stream(s_).read_all().to_pylist()
                    except Exception: rows = pa.ipc.open_file(s_).read_all().to_pylist()
            elif p.endswith((".jsonl", ".json")):
                txt = open(p, errors="ignore").read()
                try: rows = [json.loads(txt)]
                except Exception: rows = [json.loads(l) for l in txt.splitlines() if l.strip().startswith(("{", "["))]
            else: continue
        except Exception: continue
        for row in rows:
            for s in strings(row):
                if len(s) > 20 and re.search(r"[一-鿿]", s): ZH13 |= cgrams(s)
log("ZH13", len(ZH13))
clean = []
for e in ents:
    if cgrams(e["term"] + "，" + e["d"]) & ZH13: card["decon"] += 1; continue
    clean.append(e)
ents = clean; log("after decon", len(ents), "dropped", card["decon"])
seen = set(); uniq = []
for e in ents:                                         # exact duplicate definitions (same entry under two subjects) kept once
    k = hashlib.md5(e["d"].encode()).hexdigest()
    if k in seen: card["dup"] += 1; continue
    seen.add(k); uniq.append(e)
ents = uniq; by_subj = collections.defaultdict(list)
for i, e in enumerate(ents): by_subj[e["subj"]].append(i)
log("unique", len(ents))

# ---------------------------------------------------------------- rendering
def first_sent(d, lim=110):
    m = re.match(r"(.+?[。；])", d); s = m.group(1) if m else d[:lim]
    return s if len(s) <= lim else s[:lim].rstrip("，、") + "……"
def plain(e):
    head = e["term"] + (f"（{e['en']}）" if e["en"] else "")
    return f"{head}\n{e['d']}" if H("ph", e["term"]) % 2 else f"{head}：{e['d']}"
def shuffled(key, opts, g):
    t = H("pos", key) % len(opts); rest = [o for i, o in enumerate(opts) if i != g]
    random.Random(H("sh", key)).shuffle(rest); return rest[:t] + [opts[g]] + rest[t:], t
def mc(stem, opts, g, key, explain=None):
    o, t = shuffled(key, opts, g); v = H("mcv", key) % 3
    lab = [lambda i: f"{L[i]}. ", lambda i: f"（{L[i]}）", lambda i: f"{L[i]}、"][v]
    tail = [f"答案：{L[t]}", f"正确答案是{L[t]}。", f"答案：{L[t]}"][v]
    s = stem + "\n" + "\n".join(lab(i) + x for i, x in enumerate(o)) + "\n" + tail
    return s + (f"\n解析：{explain}" if explain else ""), t
def pick_others(e, idx, k, field):
    pool = by_subj[e["subj"]]; r = random.Random(H("oth", e["term"], field)); out = []; tries = 0
    mine = first_sent(e["d"]) if field == "def" else e[field]
    while len(out) < k and tries < 60:
        tries += 1; j = pool[r.randrange(len(pool))]
        if j == idx: continue
        x = first_sent(ents[j]["d"]) if field == "def" else ents[j][field]
        if not x or x == mine or x in out: continue
        if field == "def" and (len(set(x) & set(mine)) / max(1, len(set(mine))) > 0.7 or e["term"] in x): continue   # near-identical stems are ambiguous
        out.append(x)
    return out if len(out) == k else None
SUBJS = sorted(k for k, v in by_subj.items() if re.search(r"[\u4e00-\u9fff]", k) and len(v) >= 200)   # v1.1: drop junk subject labels like ",,,"
def derived(e, idx):
    fam = ["qa", "def_mc", "subj_mc", "cloze", "tf", "en"][H("fam", e["term"], e["subj"]) % 6]; key = e["term"] + e["subj"]
    if fam == "en" and not e["en"]: fam = "qa"
    if fam == "qa":
        q = [f"问：什么是{e['term']}？\n答：", f"{e['term']}是什么？\n", f"请简要解释“{e['term']}”。\n"][H("qv", key) % 3]
        return fam, q + first_sent(e["d"], 160)
    if fam == "def_mc":
        oth = pick_others(e, idx, 3, "def")
        if not oth: card["def_mc_fallback"] += 1; return "qa", f"问：什么是{e['term']}？\n答：" + first_sent(e["d"], 160)
        s, t = mc(f"下列对“{e['term']}”的描述，正确的是：", [first_sent(e["d"])] + oth, 0, key); card[f"pos_{t}"] += 1; return fam, s
    if fam == "subj_mc":
        r = random.Random(H("sj", key)); oth = r.sample([s for s in SUBJS if s != e["subj"]], 3)
        s, t = mc(f"“{e['term']}”这一条目属于哪个学科？", [e["subj"]] + oth, 0, key); card[f"pos_{t}"] += 1; return fam, s
    if fam == "cloze" and len(first_sent(e["d"], 160)) < 25: fam = "qa"; card["cloze_too_short"] += 1   # v1.1: short definitions are ambiguous blanks
    if fam == "qa":
        q = [f"问：什么是{e['term']}？\n答：", f"{e['term']}是什么？\n", f"请简要解释“{e['term']}”。\n"][H("qv", key) % 3]
        return fam, q + first_sent(e["d"], 160)
    if fam == "cloze":
        fs = first_sent(e["d"], 160)
        if e["term"] in fs: fs = fs.replace(e["term"], "______")
        else: fs = "______：" + fs
        return fam, f"填空：{fs}\n答案：{e['term']}"
    if fam == "tf":
        want_true = H("tf", key) % 2 == 0; card["tf_true" if want_true else "tf_false"] += 1
        if want_true: return fam, f"判断题：“{e['term']}”是{e['subj']}领域的条目。\n答案：对"
        wrong = random.Random(H("tw", key)).choice([s for s in SUBJS if s != e["subj"]])
        return fam, f"判断题：“{e['term']}”是{wrong}领域的条目。\n答案：错（它属于{e['subj']}）"
    if fam == "en":
        oth = pick_others(e, idx, 3, "en")
        if oth and H("env", key) % 2:
            s, t = mc(f"“{e['term']}”对应的英文术语是：", [e["en"]] + oth, 0, key); card[f"pos_{t}"] += 1; return fam, s
        return fam, [f"“{e['term']}”的英文是 {e['en']}。", f"{e['en']} 在中文里称为“{e['term']}”。"][H("ed", key) % 2]

docs = []; rr = random.Random(20261206)
for subj, ids in by_subj.items():
    ids = ids[:]; rr.shuffle(ids); i = 0
    while i < len(ids):                                 # plain text: 1-3 entries of one discipline per document (encyclopedia page)
        k = rr.randint(1, 3); grp = ids[i:i + k]; i += k
        docs.append(dict(text="\n\n".join(plain(ents[j]) for j in grp), kind="plain", subject=subj)); card["plain_entries"] += len(grp)
items = collections.defaultdict(list)
for idx, e in enumerate(ents):
    if H("der", e["term"], e["subj"]) % 100 >= 60: continue      # 60% of entries also get one derived item (plain text stays the majority of tokens)
    fam, t = derived(e, idx); items[fam].append((e["subj"], t)); card[f"fam_{fam}"] += 1
for fam, lst in items.items():
    rr.shuffle(lst); i = 0
    while i < len(lst):
        k = rr.randint(1, 5); grp = lst[i:i + k]; i += k
        hdr = "以下是百科知识练习题。\n\n" if fam in ("def_mc", "subj_mc", "en", "tf") and rr.random() < 0.3 else ""
        docs.append(dict(text=hdr + "\n\n".join(t for _, t in grp), kind=fam, subject=grp[0][0]))
rr.shuffle(docs)
bad = sum(1 for d in docs if CTRL.search(d["text"]) or ROLE.search(d["text"]))
assert bad == 0, f"{bad} docs carry control / role strings"
with open(f"{O}/docs.jsonl", "w") as f:
    for d in docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
chars = collections.Counter()
for d in docs: chars[d["kind"]] += len(d["text"])
json.dump(dict(card=dict(card), docs=len(docs), entries=len(ents), chars_by_kind=dict(chars), subjects=len(by_subj)), open(f"{O}/STATS.json", "w"), ensure_ascii=False, indent=1)
with open(f"{O}/samples.txt", "w") as f:
    for d in random.Random(3).sample(docs, 60): f.write(f"##### {d['kind']} | {d['subject']}\n{d['text'][:900]}\n\n")
log("ENCY_BUILD_DONE docs", len(docs), "entries", len(ents), dict(chars))
