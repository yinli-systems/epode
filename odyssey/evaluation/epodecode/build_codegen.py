#!/usr/bin/env python3
"""build_codegen.py [--only PREFIX] (local, nice 19, one process at a time; 2026-12-04
-> 4 levels x 100). Builds and checks the EpodeCode-400 set from problems/*.py.

Each problems/*.py defines P = [dict(...), ...] with
  id        e.g. "easy_001" (level prefix: easy / medium / hard / vhard)
  entry     the function name
  prompt    HumanEval-style: imports + signature + docstring with >>> examples (the model completes the body)
  solution  the canonical body (indented, appended to the prompt)
  tests     list of strings; each is either a Python expression for the argument tuple, e.g. "([3, 1, 2], 2)",
            or a snippet that assigns `args` (for generated / large inputs, e.g. a seeded random list)
  mutants   list of (old, new) text replacements on the solution; each must make the check FAIL (wrong / error / timeout)
  float_tol optional: compare floats with this absolute tolerance
Checks, per problem (each run in a fresh `python3 -I` subprocess with a time limit):
  1 the docstring examples pass (doctest on prompt + solution)
  2 expected outputs are computed with the canonical solution (inputs deep-copied); the emitted test is
    "def check(candidate):" with one assert per case (snippets kept inline, so big inputs are not stored as literals)
  3 prompt + solution + test passes; every mutant fails (a surviving mutant = weak tests -> listed, the set is not frozen)
Writes epodecode_v1/problems.jsonl (task_id, prompt, canonical_solution, test, entry_point, level) + per-level files + REPORT.json."""
import glob, importlib.util, json, os, re, subprocess, sys, tempfile, textwrap
H = os.path.dirname(os.path.abspath(__file__)); OUT = f"{H}/epodecode_v1"; os.makedirs(OUT, exist_ok=True)
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
LEVELS = ["easy", "medium", "hard", "vhard"]
def run(code, timeout):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f: f.write(code); p = f.name
    try:
        r = subprocess.run(["nice", "-n", "19", sys.executable, "-I", p], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr) if r.returncode == 0 else (r.stdout + r.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
    finally:
        os.unlink(p)
def load():
    probs = []
    for f in sorted(glob.glob(f"{H}/problems/*.py")):
        spec = importlib.util.spec_from_file_location(os.path.basename(f)[:-3], f); mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod); probs += [dict(p, _file=os.path.basename(f)) for p in mod.P]
    return probs
def args_code(t):
    t = textwrap.dedent(t).strip("\n")
    return t if re.search(r"(?m)^args\s*=", t) else f"args = {t}"
def expected_of(p):
    """Run the canonical solution on every test input; returns list of repr(expected) or raises."""
    tests = [args_code(t) for t in p["tests"]]
    body = p["prompt"] + p["solution"] + "\nimport copy, json\n_out = []\n"
    for i, t in enumerate(tests):
        body += f"\n# case {i}\n" + t + f"\n_out.append(repr({p['entry']}(*copy.deepcopy(args))))\n"
    body += "print('@@' + json.dumps(_out))\n"
    rc, out = run(body, 60)
    if rc != 0 or "@@" not in out: raise RuntimeError(f"solution run failed rc={rc}: {out[-600:]}")
    return tests, json.loads(out.split("@@")[-1].strip().splitlines()[0])
def make_test(p, tests, exp):
    tol = p.get("float_tol")
    lines = ["", "def _close(a, b, tol):", "    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):",
             "        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))",
             "    if isinstance(a, float) or isinstance(b, float):", "        return abs(a - b) <= tol",
             "    return a == b", "", "", "def check(candidate):", "    import copy, random"] if tol else \
            ["", "", "def check(candidate):", "    import copy, random"]
    for t, e in zip(tests, exp):
        lines += ["    " + l for l in t.splitlines()]
        lines.append(f"    assert _close(candidate(*copy.deepcopy(args)), {e}, {tol})" if tol else f"    assert candidate(*copy.deepcopy(args)) == {e}")
    return "\n".join(lines) + "\n"
def main():
    probs = load(); rep = dict(problems=0, by_level={}, errors=[], weak=[], ids_dup=[])
    seen = set(); rows = []
    for p in probs:
        if only and not p["id"].startswith(only): continue
        pid = p["id"]; lvl = pid.split("_")[0]
        if pid in seen: rep["ids_dup"].append(pid)
        seen.add(pid)
        try:
            assert lvl in LEVELS, f"level {lvl}"
            assert p["prompt"].rstrip().endswith('"""'), "prompt must end with the docstring"
            assert f"def {p['entry']}(" in p["prompt"], "entry not in prompt"
            rc, out = run(p["prompt"] + p["solution"] + f"\nimport doctest, sys\nr = doctest.run_docstring_examples({p['entry']}, globals(), name='{p['entry']}', verbose=False)\n", 30)
            if rc != 0 or "Failed example" in out: raise RuntimeError("docstring examples fail: " + out[-500:])
            tests, exp = expected_of(p)
            test = make_test(p, tests, exp)
            limit = 3.0 * p.get("time_mult", 1)
            rc, out = run(p["prompt"] + p["solution"] + "\n" + test + f"\ncheck({p['entry']})\n", limit + 2)
            if rc != 0: raise RuntimeError(f"canonical fails its own test rc={rc}: {out[-500:]}")
            survived = []
            for old, new in p.get("mutants", []):
                assert old in p["solution"], f"mutant text not in solution: {old!r}"
                sol = p["solution"].replace(old, new, 1)
                rc, out = run(p["prompt"] + sol + "\n" + test + f"\ncheck({p['entry']})\n", limit + 2)
                if rc == 0: survived.append([old, new])
            if survived: rep["weak"].append(dict(id=pid, survived=survived))
            if len(p.get("mutants", [])) < 2: rep["weak"].append(dict(id=pid, note="fewer than 2 mutants"))
            rows.append(dict(task_id=f"EpodeCode/{pid}", prompt=p["prompt"], canonical_solution=p["solution"], test=test,
                             entry_point=p["entry"], level=lvl, n_tests=len(tests)))
            rep["by_level"][lvl] = rep["by_level"].get(lvl, 0) + 1
        except Exception as e:
            rep["errors"].append(dict(id=pid, file=p["_file"], error=str(e)[:700]))
    rep["problems"] = len(rows)
    rows.sort(key=lambda r: (LEVELS.index(r["level"]), r["task_id"]))
    if not only:
        with open(f"{OUT}/problems.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for lv in LEVELS:
            with open(f"{OUT}/{lv}.jsonl", "w") as f:
                for r in rows:
                    if r["level"] == lv: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(rep, open(f"{OUT}/REPORT.json", "w"), indent=1)
    print("BUILD", json.dumps({k: rep[k] for k in ("problems", "by_level", "ids_dup")}), "errors", len(rep["errors"]), "weak", len(rep["weak"]))
    for e in rep["errors"]: print("ERROR", e["id"], e["error"][:400])
    for w in rep["weak"]: print("WEAK", w)
if __name__ == "__main__":
    main()
