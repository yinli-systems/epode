"""Test-execution audit for competitive-programming qa sources. usage: audit_tests.py SOURCE(code_contests|taco|apps|codeforces) N SEED
Draws N random problems from norm/code/qa_<SOURCE>, takes the FIRST rendered solution (the one shown in `text`; python3 only; stdin-style problems only; call-based fn_name problems are skipped and counted),
re-fetches the dataset's own tests (code_contests: public+private+generated; taco/apps: input_output; codeforces: statement examples only = meta.tests),
runs each solution as a subprocess in a private temp dir: no network (socket/subprocess/os.system blocked inside the runner + static scan), RLIMIT_AS 2 GiB, CPU 10 s, wall 10 s per test, cleaned env.
Pass = all tests (<= 25) produce the expected output (token-wise, floats rel 1e-6). Prints per-problem result and pass rate."""
import os, sys, json, random, re, subprocess, tempfile, shutil, glob, resource, collections
sys.path.insert(0, "/opt/pretrain_next/data500b/worker_lib")
from normlib import read_shard
from huggingface_hub import hf_hub_download, HfApi
import pyarrow.parquet as pq
src, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
RUNNER = r'''
import sys, builtins, socket
def _deny(*a, **k): raise OSError("network/process disabled in audit sandbox")
socket.socket = _deny; socket.create_connection = _deny
import subprocess, os
subprocess.Popen = _deny; os.system = _deny; os.popen = _deny
for n in ("fork","forkpty","execv","execve","execl","execlp","execvp","spawnv","spawnl"): 
    if hasattr(os, n): setattr(os, n, _deny)
src = open(sys.argv[1]).read()
sys.argv = [sys.argv[1]]
exec(compile(src, "solution", "exec"), {"__name__": "__main__"})
'''
BAD = re.compile(r"\b(socket|urllib|requests|subprocess|os\.system|os\.popen|shutil\.rmtree|os\.remove|os\.unlink|ctypes|__import__)\b")
def lim():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (10, 10)); resource.setrlimit(resource.RLIMIT_NPROC, (512, 512)); os.setsid()
def same(a, b):
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb): return False
    for x, y in zip(ta, tb):
        if x == y: continue
        try:
            fx, fy = float(x), float(y)
            if abs(fx - fy) <= 1e-6 * max(1, abs(fy)): continue
        except ValueError: pass
        return False
    return True
norm = f"/opt/pretrain_next/data500b/norm/code/qa_{src}"
docs = [r for f in sorted(glob.glob(norm + "/*.jsonl.zst")) for r in read_shard(f)]
random.Random(seed).shuffle(docs)
tmp = tempfile.mkdtemp(prefix="auditrun_", dir="/opt/pretrain_next/data500b/work/code"); open(f"{tmp}/runner.py", "w").write(RUNNER)
RAW = "/opt/pretrain_next/data500b/raw/code/audit_tests"
def tests_for(r):
    m = r["meta"]; name = m.get("name")
    if src == "codeforces": return [(t["input"], t["output"]) for t in m["tests"]]
    if src == "apps":
        global APPS
        if "APPS" not in globals():
            APPS = {}
            for l in open(hf_hub_download("codeparrot/apps", "train.jsonl", repo_type="dataset", local_dir=RAW)):
                d = json.loads(l); APPS[str(d["id"])] = d["input_output"]
        j = json.loads(APPS[str(m["apps_problem_id"])] or "{}")
        if j.get("fn_name"): return None
        return list(zip(j.get("inputs", []), j.get("outputs", [])))
    if src == "code_contests":
        global CC
        if "CC" not in globals():
            CC = {}
            for fn in [f for f in HfApi().list_repo_files("deepmind/code_contests", repo_type="dataset") if f.startswith("data/train")]:
                p = hf_hub_download("deepmind/code_contests", fn, repo_type="dataset", local_dir=RAW)
                for x in pq.ParquetFile(p).read(columns=["name", "public_tests", "private_tests", "generated_tests"]).to_pylist():
                    if x["name"] in WANT: CC[x["name"]] = x
                os.remove(p)
        x = CC[name]; out = []
        for k in ("public_tests", "private_tests", "generated_tests"):
            out += list(zip(x[k]["input"], x[k]["output"]))
        return out
    if src == "taco":
        global TA
        if "TA" not in globals():
            TA = {}
            for fn in [f for f in HfApi().list_repo_files("BAAI/TACO", repo_type="dataset") if f.startswith("ALL/train")]:
                p = hf_hub_download("BAAI/TACO", fn, repo_type="dataset", local_dir=RAW)
                for x in pq.ParquetFile(p).read(columns=["question", "input_output"]).to_pylist():
                    h = x["question"][:200]
                    if h in WANTQ: TA[h] = x["input_output"]
                os.remove(p)
        j = json.loads(TA[r["text"][:200]] or "{}")
        if j.get("fn_name"): return None
        return [(a, b) for a, b in zip(j.get("inputs", []), j.get("outputs", [])) if isinstance(a, str) and isinstance(b, str)]
WANT = set(); WANTQ = set()
cand = [r for r in docs if r["text"].split("```")[1:2] and "Python 3" in r["text"].split("## Solution (", 1)[-1][:12]][:N * 3]
for r in cand: WANT.add(r["meta"].get("name")); WANTQ.add(r["text"][:200])
res = collections.Counter(); rows = []
for r in cand:
    if res["problems"] >= N: break
    code = r["meta"]["solutions"][0]
    if code["lang"] != "python3": continue
    if (r["meta"].get("fn_name")): res["skipped_call_based"] += 1; continue
    if BAD.search(code["code"]): res["skipped_unsafe_static"] += 1; continue
    try: tests = tests_for(r)
    except Exception as e: tests = None; print("tests err", repr(e)[:100])
    if not tests: res["skipped_no_tests"] += 1; continue
    tests = [(i, o) for i, o in tests if isinstance(i, str) and isinstance(o, str) and len(i) < 200000][:25]
    if not tests: res["skipped_no_tests"] += 1; continue
    open(f"{tmp}/sol.py", "w").write(code["code"]); ok = 0; why = ""
    for i, o in tests:
        try:
            p = subprocess.run([sys.executable, "-I", f"{tmp}/runner.py", f"{tmp}/sol.py"], input=i, capture_output=True, text=True, timeout=10, cwd=tmp, env={"PATH": "/usr/bin:/bin"}, preexec_fn=lim)
            if p.returncode == 0 and same(p.stdout, o): ok += 1
            else: why = (p.stderr[-120:] if p.returncode else "wrong answer"); 
        except subprocess.TimeoutExpired: why = "timeout"
    res["problems"] += 1; res["pass_all"] += (ok == len(tests)); rows.append((r["id"], ok, len(tests), why.replace("\n", " ")))
    print(r["id"], f"{ok}/{len(tests)}", why.replace("\n", " ")[:100], flush=True)
print("SUMMARY", src, dict(res), "pass_rate=%.3f" % (res["pass_all"] / max(1, res["problems"])))
shutil.rmtree(tmp, ignore_errors=True)
