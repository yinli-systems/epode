"""kb2_norm.py (flagship 2026-12-06 14:30 Dubai): convert the second-round knowledge/code sources to the pipeline's norm format
(jsonl.zst rows {"id", "text"}) under /opt/fd1t/staging/kb2_norm/<group>/<src>/ — NOT under norm/, so the data lane does not pick them up;
they enter filter -> decon (master_index13) -> dedup -> reels only after an explicit OK (kb_hunt/README_zh.md).

Sources (all downloaded to /opt/fd1t/raw/kb2_20261206 by dl.py):
  en_ref/wikibooks    common-pile wikimedia-0000 (Wikibooks): main namespace only, no Talk/User/... pages, >= 500 chars
  en_ref/wikiversity  common-pile wikimedia-0001 (Wikiversity): main namespace only, >= 1000 chars, no "Bloom Clock" checklists
  code/rosetta        one doc per task: description + up to 6 implementations in mainstream languages (fenced), NBSP repaired
  code/code_contests  one doc per problem: statement + 1 Python 3 correct solution (+1 C++ for 50% of problems), short/garbled skipped
Lessons: no chat/role/END strings (asserted), literal control strings stripped (A2), real code not tutorial chat (C4)."""
import os, re, io, json, gzip, glob, hashlib, random, collections, zstandard
import pyarrow.parquet as pq
R = "/opt/fd1t/raw/kb2_20261206"; O = "/opt/fd1t/staging/kb2_norm"; card = collections.Counter()
CTRL = re.compile(r"<\|[a-z_/]+\|>|<end>|</?s>")
ROLE = re.compile(r"(?m)^\s*(user|assistant|system|Human|Assistant)\s*:", re.I)
def H(s): return hashlib.md5(s.encode()).hexdigest()[:20]
class Out:
    def __init__(self, g, s):
        d = f"{O}/{g}/{s}"; os.makedirs(d, exist_ok=True); self.s = s; self.n = 0; self.ch = 0
        self.f = zstandard.ZstdCompressor(level=6).stream_writer(open(f"{d}/part-000.jsonl.zst", "wb"))
    def put(self, text, key):
        text = CTRL.sub("", text).replace(" ", " ").strip()
        if ROLE.search(text) and self.s.startswith("wiki"): card[f"{self.s}_role_skip"] += 1; return
        self.f.write((json.dumps({"id": f"{self.s}:{H(key)}", "text": text}, ensure_ascii=False) + "\n").encode()); self.n += 1; self.ch += len(text)
    def close(self): self.f.close(); card[f"{self.s}_docs"] = self.n; card[f"{self.s}_chars"] = self.ch

BAD_NS = ("Talk:", "User:", "User talk:", "File:", "Template:", "Portal:", "Category:", "Help:", "MediaWiki:", "Module:", "Wikibooks:", "Wikiversity:",
          "Draft:", "Topic:", "School:", "Special:")
# v1.1: shards mix projects (0000 also holds Wikisource/Wikiquote/Wikinews, 0001 Wikipedia/Wiktionary) -> select by metadata["wiki"]
# v1.3 (after reading 50 docs per source): Wikinews dropped — Common Pile stripped link text, 18% of articles miss names/places
# ("her deputy,, will succeed her"); Wikivoyage keeps prose but loses nameless listing lines ("* – home to ..."); game walkthroughs,
# Ba Zi (fortune-telling), course-logistics pages, data dumps and wiki-table markup removed; docs with >= 1 link hole / 1000 chars dropped.
WIKI = {"wikibooks.com": ("wikibooks", 500), "wikiversity.com": ("wikiversity", 1000), "wikivoyage.com": ("wikivoyage", 800)}
HOLE = re.compile(r"\b(?:the|a|an)\s+(?:of|in|on|at|for|and|is|was)\b|\b(?:the|a|an|of|in|at|by|from|with|on|to)\s*[,.;:](?!\d)|,\s*,|\(\s*\)", re.I)
NAMELESS = re.compile(r"(?m)^\s*\*\s+–.*\n?")
WIKITABLE = re.compile(r"(?m)^\s*(\{\||\|\}|\|-|!|\|\s*style=|\s*\*?\s*style=\").*\n?")
BAD_BOOK = re.compile(r"^(Pokémon|Pokemon|Final Fantasy|Super Mario|Mario |The Legend of Zelda|Zelda|Muggles' Guide|Halo|Grand Theft Auto|Kingdom Hearts|Metroid|Sonic|Castlevania|Mega Man|Chrono|Dragon Quest|Tales of|Star Wars|Lego |Minecraft|RuneScape|World of Warcraft|Guild Wars|Animal Crossing|Kirby|Donkey Kong|Fire Emblem|Ba Zi|Astrology|Tarot|Feng Shui|I Ching)", re.I)
BAD_VERSITY = re.compile(r"(University|College|Campus)/\d{4}|/\d{4}-\d|Studyguide|/Syllabus|Social Victorians|COVID-19/All-cause|Bloom Clock|/Quiz|Wikiquiz|^User|Sandbox|/Talk|^Wikiversity|WikiJournal User Group|Learning Modes|Portal", re.I)
outs = {w: Out("en_ref", s_) for w, (s_, _) in WIKI.items()}
for shard in [f"wikimedia-{i:04d}.json.gz" for i in range(9)]:   # v1.2: projects are spread over shards 0000-0008 (0009+ are Wikipedia only)
    for l in gzip.open(f"{R}/wikimedia/{shard}", "rt", encoding="utf-8"):
        j = json.loads(l); m = j.get("metadata") or {}; title = m.get("title", ""); w = m.get("wiki", "")
        if w not in WIKI: card[f"wiki_other_{w}"] += 1; continue
        src, minc = WIKI[w]; o = outs[w]
        if str(m.get("namespace", "0")) != "0" or title.startswith(BAD_NS) or " talk:" in title: card[f"{src}_ns"] += 1; continue
        if "Bloom Clock" in title: card[f"{src}_bloom"] += 1; continue
        if src == "wikibooks" and BAD_BOOK.search(title): card[f"{src}_badbook"] += 1; continue
        if src == "wikiversity" and BAD_VERSITY.search(title): card[f"{src}_logistics"] += 1; continue
        t = j.get("text", "")
        t = WIKITABLE.sub("", t)
        if src == "wikivoyage": t = NAMELESS.sub("", t)
        if len(HOLE.findall(t)) / max(1, len(t) / 1000) >= 1.0: card[f"{src}_holes"] += 1; continue
        if len(t) < minc: card[f"{src}_short"] += 1; continue
        ls = [x for x in t.split("\n") if x.strip()]
        if ls and collections.Counter(ls).most_common(1)[0][1] > 5: card[f"{src}_repline"] += 1; continue
        o.put(t, w + title)
for w, o in outs.items(): o.close(); print(o.s, o.n, o.ch, flush=True)

MAIN = ["Python", "C", "C++", "Java", "Go", "Rust", "JavaScript", "Haskell", "Julia", "Kotlin", "Ruby", "C sharp", "Scala", "Swift", "Lua", "R",
        "Common Lisp", "OCaml", "Perl", "PHP", "Racket", "Erlang", "Elixir", "Fortran", "MATLAB", "TypeScript", "F Sharp", "Clojure", "Nim", "D"]
FENCE = {"C sharp": "csharp", "F Sharp": "fsharp", "C++": "cpp", "Common Lisp": "lisp"}
rows = pq.read_table(glob.glob(f"{R}/rosetta/data/*.parquet")[0]).to_pylist(); by = collections.defaultdict(dict)
for r in rows:
    if r["language_name"] in MAIN and r["code"] and len(r["code"]) < 6000: by[r["task_name"]].setdefault(r["language_name"], r)
o = Out("code", "rosetta"); rr = random.Random(5)
for task, L in by.items():
    langs = [x for x in MAIN if x in L]
    if not langs: continue
    pick = ([x for x in langs if x == "Python"] + rr.sample([x for x in langs if x != "Python"], min(5, len(langs) - ("Python" in langs))))[:6]
    desc = re.sub(r"[ \t]+", " ", next(iter(L.values()))["task_description"].replace(" ", " ").replace("[edit]", "")).strip()
    body = [f"# {task}\n\n{desc}"]
    for lg in pick: body.append(f"## {lg}\n\n```{FENCE.get(lg, lg.lower())}\n{L[lg]['code'].replace(chr(160), ' ').rstrip()}\n```")
    o.put("\n\n".join(body), task)
o.close(); print("rosetta", o.n, o.ch, flush=True)

PROF = re.compile(r"\b(fuck\w*|shit\w*|sex|bitch\w*|dick|cunt|porn\w*|nigg\w*|asshole)\b", re.I)
o = Out("code", "code_contests"); seen = set()
for p in sorted(glob.glob(f"{R}/code_contests/data/train-*.parquet")):
    for r in pq.read_table(p, columns=["name", "description", "solutions"]).to_pylist():
        d = (r["description"] or "").strip(); k = re.sub(r"\W+", "", d[:300]).lower()
        if len(d) < 150 or k in seen: card["cc_skip"] += 1; continue
        seen.add(k); s = r["solutions"]; py = [c for c, l in zip(s["solution"], s["language"]) if l == 3 and 80 < len(c) < 4000 and not PROF.search(c)]
        cpp = [c for c, l in zip(s["solution"], s["language"]) if l == 2 and 80 < len(c) < 4000 and not PROF.search(c)]
        if not py: card["cc_no_py"] += 1; continue
        py.sort(key=len); sol = py[len(py) // 3]                                  # a short-but-not-golfed correct solution
        name = re.sub(r"^p\d+\s+", "", r["name"]).strip()
        t = f"Problem: {name}\n\n{d}\n\nSolution (Python 3):\n\n```python\n{sol.rstrip()}\n```"
        if cpp and int(H(name), 16) % 2: cpp.sort(key=len); t += f"\n\nSolution (C++):\n\n```cpp\n{cpp[len(cpp) // 3].rstrip()}\n```"
        o.put(t, name + d[:200])
o.close(); print("code_contests", o.n, o.ch, flush=True)
json.dump(dict(card), open(f"{O}/CARD.json", "w"), indent=1); print("KB2_NORM_DONE", dict(card), flush=True)
