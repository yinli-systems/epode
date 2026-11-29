"""Execution-verify competitive-programming qa sources: keep only solutions that pass the stored tests (meta.tests). usage: verify_qa.py SOURCE [WORKERS]
in : norm/code/qa_<SOURCE>/ (adapter output)   out: norm/code/qa_<SOURCE>_verified/  (same ids; meta.solutions = passing ones; meta.verified = {"n_tests":..,"langs":..}).
Sandbox: each run is a subprocess in a private temp dir under work/code/, no network (socket / subprocess / os.system disabled inside the runner + static scan of the source for socket/urllib/requests/subprocess/...),
RLIMIT_AS 2 GiB, CPU 6 s, wall 8 s; env cleaned. python3 solutions run with `python3 -I`; C++ solutions are compiled with g++ -O2 and run under the same limits; other languages are not verified -> dropped
(except sources with judge verdicts: codeforces keeps all, verified only for python3 on statement examples).
Call-based problems (meta.fn_name): runner imports the solution, builds Solution() if present, calls fn_name(*args) and compares to the expected JSON value.
A problem is dropped if no solution passes all its tests; problems with no runnable tests are dropped (counted)."""
import os, sys, json, re, subprocess, tempfile, shutil, glob, resource, collections, hashlib
from multiprocessing import Pool
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normlib import read_shard, ShardWriter
src = sys.argv[1]; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 24
IN = f"/opt/pretrain_next/data500b/norm/code/qa_{src}"; OUT = IN + "_verified"; WORK = "/opt/pretrain_next/data500b/work/code"
RUNNER = r'''
import sys, socket, json
def _deny(*a, **k): raise OSError("network/process disabled in audit sandbox")
socket.socket = _deny; socket.create_connection = _deny
import subprocess, os
subprocess.Popen = _deny; os.system = _deny; os.popen = _deny
for n in ("fork","forkpty","execv","execve","execl","execlp","execvp","spawnv","spawnl"):
    if hasattr(os, n): setattr(os, n, _deny)
mode, path = sys.argv[1], sys.argv[2]
src = open(path).read()
if mode == "stdin":
    sys.argv = [path]
    exec(compile(src, "solution", "exec"), {"__name__": "__main__"})
else:
    fn_name = sys.argv[3]; args = json.loads(sys.stdin.read())
    ns = {"__name__": "solution"}
    exec("from typing import *\nimport math, collections, heapq, bisect, itertools, functools, re, sys, string, operator\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nfrom math import *\n", ns)
    exec(compile(src, "solution", "exec"), ns)
    if "Solution" in ns and isinstance(ns["Solution"], type) and hasattr(ns["Solution"], fn_name): f = getattr(ns["Solution"](), fn_name)
    else: f = ns[fn_name]
    r = f(*args)
    sys.stdout.write(json.dumps(r, default=lambda o: list(o) if isinstance(o, (set, tuple)) else str(o)))
'''
BAD = re.compile(r"\b(socket|urllib|requests|subprocess|os\.system|os\.popen|shutil|os\.remove|os\.unlink|ctypes|__import__|os\.fork|pathlib|open\s*\()")
BADCPP = re.compile(r"\b(system|popen|fork|execv|socket|remove|unlink|fopen|ofstream|ifstream)\b|#include\s*<(sys|unistd|netinet|arpa|fstream)")
def lim():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (6, 6)); resource.setrlimit(resource.RLIMIT_NPROC, (256, 256)); os.setsid()
def norm_json(x):
    return json.loads(json.dumps(x, default=lambda o: list(o) if isinstance(o, (set, tuple)) else str(o)))
def jeq(a, b):
    if isinstance(a, bool) or isinstance(b, bool): return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return abs(a - b) <= 1e-6 * max(1, abs(b))
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(jeq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(jeq(a[k], b[k]) for k in a)
    return a == b
def same(a, b):
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb): return False
    for x, y in zip(ta, tb):
        if x == y: continue
        try:
            if abs(float(x) - float(y)) <= 1e-6 * max(1, abs(float(y))): continue
        except ValueError: pass
        return False
    return True
def run(cmd, inp, cwd):
    try:
        p = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=8, cwd=cwd, env={"PATH": "/usr/bin:/bin"}, preexec_fn=lim)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired: return -9, ""
    except Exception: return -8, ""
def check(lang, code, tests, fn_name, tmp):
    """-> True/False/None(not verifiable)"""
    if lang == "python3":
        if BAD.search(code): return None
        try: compile(code, "s", "exec")
        except Exception: return False
        open(f"{tmp}/sol.py", "w").write(code)
        for t in tests:
            if fn_name:
                try: args = json.loads(t["input"]); exp = json.loads(t["output"])
                except Exception: return None
                rc, out = run([sys.executable, "-I", f"{tmp}/runner.py", "call", f"{tmp}/sol.py", fn_name], json.dumps(args), tmp)
                if rc != 0: return False
                try: got = json.loads(out)
                except Exception: return False
                if not (jeq(got, exp) or jeq([got], exp) or (isinstance(exp, list) and len(exp) == 1 and jeq(got, exp[0]))): return False
            else:
                rc, out = run([sys.executable, "-I", f"{tmp}/runner.py", "stdin", f"{tmp}/sol.py"], t["input"], tmp)
                if rc != 0 or not same(out, t["output"]): return False
        return True
    if lang == "cpp" and not fn_name:
        if BADCPP.search(code): return None
        open(f"{tmp}/sol.cpp", "w").write(code)
        try:
            c = subprocess.run(["g++", "-O2", "-std=c++17", "-o", f"{tmp}/sol", f"{tmp}/sol.cpp"], capture_output=True, timeout=40, cwd=tmp, env={"PATH": "/usr/bin:/bin"}, preexec_fn=lambda: os.setsid())
        except Exception: return False
        if c.returncode != 0: return False
        for t in tests:
            rc, out = run([f"{tmp}/sol"], t["input"], tmp)
            if rc != 0 or not same(out, t["output"]): return False
        return True
    return None
def work(r):
    m = r["meta"]; tests = m.get("tests") or []; fn_name = m.get("fn_name")
    tmp = tempfile.mkdtemp(prefix="vq_", dir=WORK); open(f"{tmp}/runner.py", "w").write(RUNNER)
    try:
        good, st = [], collections.Counter()
        if not tests: return r["id"], [], collections.Counter(no_tests=1)
        for s in m["solutions"]:
            ok = check(s["lang"], s["code"], tests, fn_name, tmp)
            if ok: good.append(s); st[s["lang"] + "_pass"] += 1
            elif ok is None:
                st[s["lang"] + "_unverifiable"] += 1
                if src == "codeforces": good.append(s)       # judge-accepted submissions are kept even when not runnable here
            else: st[s["lang"] + "_fail"] += 1
        return r["id"], good, st
    finally: shutil.rmtree(tmp, ignore_errors=True)
if __name__ == "__main__":
    import adapt_qa_competitive as A
    os.makedirs(OUT, exist_ok=True); tot = collections.Counter()
    for f in sorted(glob.glob(IN + "/*.jsonl.zst")):
        tag = os.path.basename(f).replace("part-", "").split("-0")[0] if False else os.path.basename(f)[:-len(".jsonl.zst")].replace("part-", "")
        if ShardWriter.is_done(OUT, tag): continue
        docs = list(read_shard(f)); byid = {d["id"]: d for d in docs}
        man = json.load(open(IN + "/MANIFEST.json"))
        w = ShardWriter(OUT, "qa_" + src, "code", man["license"], man["repo"], man["config"], man["revision"], man["selection"] + " ; EXECUTION-VERIFIED (verify_qa.py): only solutions passing meta.tests kept", tag)
        st = collections.Counter()
        with Pool(WORKERS) as pool:
            for did, good, s in pool.imap_unordered(work, docs, chunksize=4):
                st.update(s); d = byid[did]
                if not good: st["dropped_problem"] += 1; continue
                head = d["text"].split("\n## Solution (")[0].rstrip("\n") + "\n"
                good = A.pick([(g["lang"], g["code"]) for g in good]) if src != "codeforces" else A.pick([(g["lang"], g["code"]) for g in good])
                text = head
                for l, c in good[:2]: text += f"\n## Solution ({A.LABEL.get(l, l)})\n\n```{A.FENCE.get(l, l)}\n{c}```\n"
                meta = dict(d["meta"], solutions=[{"lang": l, "code": c} for l, c in good], verified=True)
                st["kept_problem"] += 1
                w.add(text, d["lang"], orig_id=d["id"].split(":", 1)[1], meta=meta)
        w.reject(st["dropped_problem"]); w.close(); tot.update(st)
        print("done", tag, dict(st), flush=True)
    print("TOTAL", dict(tot))
