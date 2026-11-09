#!/usr/bin/env python3
"""SWE pretraining documents for the 3B/7B MoE: issue -> verified patch (and its tests), domain swe16.

Input: /opt/data14/swe/clean/*.parquet from decontam_swe14.py (already repository-level decontaminated against every
SWE-bench variant, 13-gram checked against their test instances, and de-duplicated).

Quality rules (reports/swe_data_plan.md):
  * execution-verified only: n_fail_to_pass >= 1, or R2E-Gym (built from commits whose tests fail before / pass after).
    princeton SWE-bench train has no test information and is left out.
  * SWE-smith's `patch` field is the patch that INTRODUCES the bug (minus lines are the correct code), so it is
    reversed to get the fix.
  * R2E-Gym stores a JSON diff with whole files; it is rendered to a unified diff, and the code around each hunk
    (60 lines either side) is given before the issue as the file context, as in the SWE-bench "patch only" setting.
  * patch <= 16000 characters, issue 80..12000 characters, document <= 40000 characters; the patch must change at least
    one non-test file; one document per (repository, normalized patch) and per issue text.
  * every document is checked against the 13-gram eval index (build_reels_v12.accept).
Two layouts, chosen by a hash of the instance id: issue -> patch -> tests, or issue -> tests -> patch.
usage: build_swe16.py --clean DIR --out DIR --table T --tokenizer J
"""
import argparse, hashlib, json, os, random, re
import pyarrow.parquet as pq
import build_reels_v12 as B

MAX_PATCH, MAX_DOC, CTX = 16000, 40000, 60
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$')
TESTY = re.compile(r'(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*$|_test\.[a-z]+$|\.test\.[a-z]+$|\.spec\.[a-z]+$|(^|/)conftest\.py$')


def reverse_diff(p):
    """Invert a unified diff (swap old and new side). Hunk line counts tell header lines from body lines, so a removed
    line such as "-- comment" is never mistaken for a "--- a/file" header."""
    out, lines, i = [], p.split('\n'), 0
    while i < len(lines):
        line = lines[i]
        m = HUNK.match(line)
        if m:
            a, b, c, d, rest = m.groups()
            old_n, new_n = int(b) if b is not None else 1, int(d) if d is not None else 1
            out.append(f"@@ -{c}{',' + d if d is not None else ''} +{a}{',' + b if b is not None else ''} @@{rest}")
            i += 1; body = []
            while i < len(lines) and (old_n > 0 or new_n > 0):
                l = lines[i]
                if l.startswith('\\'):
                    body.append(l); i += 1; continue
                t = l[:1] or ' '
                if t == ' ':
                    old_n -= 1; new_n -= 1
                elif t == '-':
                    old_n -= 1
                elif t == '+':
                    new_n -= 1
                else:
                    break
                body.append(l); i += 1
            k = 0
            while k < len(body):           # inside each change run, write the (new) minus lines before the plus lines
                if body[k][:1] in ('+', '-'):
                    j = k
                    while j < len(body) and body[j][:1] in ('+', '-'):
                        j += 1
                    run = [('+' if x[0] == '-' else '-') + x[1:] for x in body[k:j]]
                    out += [x for x in run if x[0] == '-'] + [x for x in run if x[0] == '+']
                    k = j
                else:
                    out.append(body[k]); k += 1
            continue
        if line.startswith('--- ') and i + 1 < len(lines) and lines[i + 1].startswith('+++ '):
            out += ['--- ' + lines[i + 1][4:].replace('b/', 'a/', 1), '+++ ' + line[4:].replace('a/', 'b/', 1)]
            i += 2; continue
        m2 = re.match(r'index (\w+)\.\.(\w+)(.*)', line)
        out.append(f'index {m2.group(2)}..{m2.group(1)}{m2.group(3)}' if m2 else line)
        i += 1
    return '\n'.join(out)


def r2e_render(js):
    """R2E-Gym JSON diff -> (unified diff, file context excerpts)."""
    d = json.loads(js)
    diff, ctx = [], []
    for fd in d['file_diffs']:
        if fd.get('is_binary_file'):
            return None, None
        path = fd['header']['file']['path']
        diff += [f'diff --git a/{path} b/{path}', f'--- a/{path}', f'+++ b/{path}']
        old = (fd.get('old_file_content') or '').split('\n')
        spans = []
        for h in fd['hunks']:
            o, n = h['descriptor']['old_range'], h['descriptor']['new_range']
            sec = h['descriptor'].get('section') or ''
            diff.append(f"@@ -{o['start']},{o['length']} +{n['start']},{n['length']} @@" + (f' {sec}' if sec else ''))
            for ln in h['line_group']['all_lines']:
                diff.append({'context': ' ', 'deleted': '-', 'added': '+'}.get(ln['type'], ' ') + ln['content'])
            spans.append((max(1, o['start'] - CTX), min(len(old), o['start'] + o['length'] + CTX)))
        if old and old != ['']:
            spans.sort(); merged = []
            for s, e in spans:
                if merged and s <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            for s, e in merged:
                ctx.append(f'File: {path} (lines {s}-{e})\n```\n' + '\n'.join(old[s - 1:e]) + '\n```')
    return '\n'.join(diff) + '\n', '\n\n'.join(ctx)


def changed_files(p):
    return re.findall(r'^\+\+\+ b/(\S+)', p, flags=re.M) or re.findall(r'^diff --git a/\S+ b/(\S+)', p, flags=re.M)


def norm_patch(p):
    return hashlib.md5('\n'.join(l for l in p.split('\n') if l[:1] in '+-' and not l.startswith(('+++', '---'))).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ('clean', 'out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    B.setup(a.tokenizer, a.table, '', '')
    order = ['swe_gym', 'swebench_extra', 'swe_rebench_v2', 'swe_rebench', 'r2e_gym', 'swe_smith']    # human-written patches first
    seen_patch, seen_issue, docs, report = set(), set(), [], {}
    for src in order:
        st = report[src] = dict(rows=0, unverified=0, too_long=0, short_issue=0, tests_only=0, dup_patch=0, dup_issue=0,
                                render_fail=0, kept=0)
        for r in pq.read_table(f'{a.clean}/{src}.parquet').to_pylist():
            st['rows'] += 1
            if src != 'r2e_gym' and (r['n_fail_to_pass'] or 0) < 1:
                st['unverified'] += 1; continue
            issue = (r['problem_statement'] or '').strip()
            if src == 'r2e_gym':
                issue = re.sub(r'^\[ISSUE\]\s*|\s*\[/ISSUE\]\s*$', '', issue).strip()
                try:
                    patch, ctx = r2e_render(r['patch'])
                except Exception:
                    patch, ctx = None, None
                if patch is None:
                    st['render_fail'] += 1; continue
            else:
                patch, ctx = r['patch'], ''
                if src == 'swe_smith':
                    patch = reverse_diff(patch)
            if not (80 <= len(issue) <= 12000):
                st['short_issue'] += 1; continue
            if len(patch) > MAX_PATCH:
                st['too_long'] += 1; continue
            files = changed_files(patch)
            if not files or all(TESTY.search(f) for f in files):
                st['tests_only'] += 1; continue
            kp = (r['repo'].lower(), norm_patch(patch)); ki = hashlib.md5(re.sub(r'\s+', ' ', issue).encode()).hexdigest()
            if kp in seen_patch:
                st['dup_patch'] += 1; continue
            if ki in seen_issue:
                st['dup_issue'] += 1; continue
            seen_patch.add(kp); seen_issue.add(ki)
            tests = (r.get('test_patch') or '').strip()
            if len(tests) > MAX_PATCH:
                tests = ''
            head = f"Repository: {r['repo']}\n\n" + (f'{ctx}\n\n' if ctx else '') + f'Issue:\n{issue}\n\n'
            fix = f'Patch that resolves the issue:\n```diff\n{patch.rstrip()}\n```'
            tst = f'Tests that fail before the patch and pass after it:\n```diff\n{tests}\n```' if tests else ''
            test_first = tests and int(hashlib.md5(r['instance_id'].encode()).hexdigest(), 16) % 2 == 0
            body = head + ('\n\n'.join(x for x in ([tst, fix] if test_first else [fix, tst]) if x))
            if len(body) > MAX_DOC:
                st['too_long'] += 1; continue
            docs.append((src, body)); st['kept'] += 1
        print('SRC', src, json.dumps(st), flush=True)
    random.Random('swe16').shuffle(docs)
    os.makedirs(f'{a.out}/swe16', exist_ok=True)
    stats = dict(tokens=0, bytes=0, docs=0, empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0)
    seen, buf = set(), []
    with open(f'{a.out}/swe16/swe16_000.u16.tmp', 'wb') as f:
        for src, body in docs:
            if B.accept(body, stats, seen):
                buf.append(body)
            if len(buf) >= 256:
                B.flush(buf, f, [], stats)
        B.flush(buf, f, [], stats)
    os.replace(f'{a.out}/swe16/swe16_000.u16.tmp', f'{a.out}/swe16/swe16_000.u16')
    report['_written'] = stats
    json.dump(report, open(f'{a.out}/swe16/report.json', 'w'), indent=1)
    by = {}
    for src, body in docs:
        by.setdefault(src, body)
    with open(f'{a.out}/swe16/examples.txt', 'w') as f:
        for src, body in by.items():
            f.write(f'######## {src}\n{body[:6000]}\n\n')
    print('SWE16_DONE', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
