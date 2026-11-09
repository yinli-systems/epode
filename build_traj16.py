#!/usr/bin/env python3
"""SWE agent trajectories and Agentless steps for the 3B/7B mix: domains swe16_traj and swe16_agentless.

Sources (already on pod A in /opt/data14/raw15):
  CoderForge-Preview  filtered_reward1 shards only (the run's final patch passed the task's tests), OpenHands format
  Nemotron-SFT-SWE-v2 swe.jsonl (OpenHands trajectories), agentless.jsonl (file localization and SEARCH/REPLACE repair)
Rules:
  * repository-level decontamination: the task's repository (from the instance id or the /workspace path) must not
    have any SWE-bench / Lite / Verified / Multimodal / Multilingual / Live test instance (decontam_swe14 test pool,
    also matched by bare repository name); and the issue text must not share >= 10% of its 13-grams with test issues
  * the 1.8K-token OpenHands system prompt, identical in every run, becomes a one-line header
  * tool outputs longer than 2,000 characters are cut to their first 1,400 and last 400 characters
  * one trajectory per task (the shortest after compression), 2,000..120,000 characters
  * Agentless: up to 2 rows per issue, the answer must contain a SEARCH/REPLACE block or a fenced file list
  * every document goes through the 13-gram eval index and exact dedup (build_reels_v12.accept)
usage: build_traj16.py --raw15 DIR --swe /opt/data14/swe --out DIR --table T --tokenizer J [--workers 96]
"""
import argparse, collections, glob, hashlib, json, os, random, re, sys
from multiprocessing import Pool
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_reels_v12 as B
import decontam_swe14 as DS

HEADER = ('You are a software engineering agent. You work inside a checked-out repository with tools '
          '(shell commands, a file viewer/editor, a scratchpad for thinking, and finish) and resolve the issue below.')
MAXOBS, MINC, MAXC = 2000, 2000, 120000


class T:
    repos = grams = None


def cut(s):
    return s if len(s) <= MAXOBS else s[:1400] + '\n[... output truncated ...]\n' + s[-400:]


def bad_repo(r):
    r = DS.norm_repo(r)
    return r in T.repos or DS.bare(r) in T.repos


def bad_issue(text):
    g = DS.grams(text)
    return bool(g) and sum(1 for x in g if 0 < T.grams.get(x, 0) < 3) >= 0.10 * len(g)


def issue_of(text):
    m = re.search(r'<issue_description>\s*(.*?)\s*</issue_description>', text, re.S)
    if m:
        return m.group(1)
    m = re.search(r'--- BEGIN ISSUE ---\s*(.*?)\s*--- END ISSUE ---', text, re.S)
    if m:
        return m.group(1)
    m = re.search(r'### GitHub Problem Description ###\s*(.*?)\s*###', text, re.S)
    return m.group(1) if m else text[:4000]


def render_messages(msgs):
    out = [f'System: {HEADER}']
    for m in msgs:
        role, c = m['role'], (m.get('content') or '').strip()
        if role == 'system':
            continue
        if role == 'tool':
            out.append('Tool result:\n' + cut(c)); continue
        part = f'{role.capitalize()}:\n{c}' if c else f'{role.capitalize()}:'
        for tc in m.get('tool_calls') or []:
            fn = tc.get('function') or {}
            args = fn.get('arguments')
            try:
                args = json.dumps(json.loads(args), ensure_ascii=False, indent=1) if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            except Exception:
                pass
            part += f"\nTool call: {fn.get('name')}\n{args}"
        out.append(part)
    return '\n\n'.join(out)


IM = re.compile(r'<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|$)', re.S)


def render_chatml(s):
    out = [f'System: {HEADER}']
    for role, c in IM.findall(s):
        c = c.strip()
        if role == 'system':
            continue
        if role == 'tool' or c.startswith('<tool_response>'):
            c = re.sub(r'^<tool_response>\s*|\s*</tool_response>$', '', c)
            out.append('Tool result:\n' + cut(c)); continue
        out.append(f'{role.capitalize()}:\n{c}')
    return '\n\n'.join(out)


def init(repos, grams, tokenizer, table):
    T.repos, T.grams = repos, grams
    B.setup(tokenizer, table, '', '')


def coderforge(path):
    st = collections.Counter(); best = {}
    for r in pq.read_table(path, columns=['trajectory_id', 'reward', 'chat_template_applied']).to_pylist():
        st['rows'] += 1
        if (r['reward'] or 0) < 1:
            st['unresolved'] += 1; continue
        inst = r['trajectory_id'].rsplit('_run', 1)[0]
        repo = inst.rsplit('-', 1)[0].replace('__', '/', 1)
        if bad_repo(repo):
            st['test_repo'] += 1; continue
        s = r['chat_template_applied']
        if bad_issue(issue_of(s)):
            st['test_issue'] += 1; continue
        doc = render_chatml(s)
        if not (MINC <= len(doc) <= MAXC):
            st['length'] += 1; continue
        if inst not in best or len(doc) < len(best[inst]):
            best[inst] = doc
    return best, st


def nemo_swe(lines):
    st = collections.Counter(); best = {}
    for l in lines:
        st['rows'] += 1
        r = json.loads(l); msgs = r['messages']
        user = next((m['content'] for m in msgs if m['role'] == 'user'), '')
        m = re.search(r'/workspace/([\w.-]+?)__([\w.-]+?)__', user)
        if not m:
            st['no_repo'] += 1; continue
        repo = f'{m.group(1)}/{m.group(2)}'
        if bad_repo(repo):
            st['test_repo'] += 1; continue
        iss = issue_of(user)
        if bad_issue(iss):
            st['test_issue'] += 1; continue
        doc = render_messages(msgs)
        if not (MINC <= len(doc) <= MAXC):
            st['length'] += 1; continue
        key = hashlib.md5(re.sub(r'\s+', ' ', iss).encode()).hexdigest()
        if key not in best or len(doc) < len(best[key]):
            best[key] = doc
    return best, st


def nemo_agentless(lines):
    st = collections.Counter(); out = []
    for l in lines:
        st['rows'] += 1
        r = json.loads(l); msgs = r['messages']
        q = next((m['content'] for m in msgs if m['role'] == 'user'), ''); a = (msgs[-1].get('content') or '') if msgs[-1]['role'] == 'assistant' else ''
        if not ('<<<<<<< SEARCH' in a or '```' in a):
            st['no_answer_block'] += 1; continue
        iss = issue_of(q)
        if bad_issue(iss):
            st['test_issue'] += 1; continue
        doc = f'{q.strip()}\n\n{a.strip()}'
        if not (500 <= len(doc) <= 60000):
            st['length'] += 1; continue
        out.append((hashlib.md5(re.sub(r'\s+', ' ', iss).encode()).hexdigest(), doc))
    return out, st


def lines_of(path, n=2000):
    buf = []
    with open(path) as f:
        for l in f:
            buf.append(l)
            if len(buf) >= n:
                yield buf; buf = []
    if buf:
        yield buf


def write(dom, docs, out, report):
    os.makedirs(f'{out}/{dom}', exist_ok=True)
    stats = dict(tokens=0, bytes=0, docs=0, empty=0, eval_13gram=0, duplicate_local=0, duplicate_global=0)
    seen, buf = set(), []
    random.Random(dom).shuffle(docs)
    with open(f'{out}/{dom}/{dom}_000.u16.tmp', 'wb') as f:
        for d in docs:
            if B.accept(d, stats, seen):
                buf.append(d)
            if len(buf) >= 128:
                B.flush(buf, f, [], stats)
        B.flush(buf, f, [], stats)
    os.replace(f'{out}/{dom}/{dom}_000.u16.tmp', f'{out}/{dom}/{dom}_000.u16')
    report[dom + '_written'] = stats
    with open(f'{out}/{dom}/examples.txt', 'w') as f:
        for d in docs[:3]:
            f.write('########\n' + d[:8000] + '\n\n')
    print('WROTE', dom, json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ('raw15', 'swe', 'out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    raw = f'{a.swe}/raw'
    repos, grams = set(), collections.Counter()
    for d, splits in DS.TEST.items():
        for sp in splits:
            df = DS.load(f'{raw}/{d}', sp if sp else None)
            for _, r in df.iterrows():
                rr = DS.norm_repo(r.get('repo')); repos.add(rr); repos.add(DS.bare(rr))
                for g in DS.grams(r.get('problem_statement')):
                    grams[g] += 1
    print('TEST repos', len(repos), 'grams', len(grams), flush=True)
    B.setup(a.tokenizer, a.table, '', '')
    report = {}
    with Pool(a.workers, initializer=init, initargs=(repos, grams, a.tokenizer, a.table)) as pool:
        best, st = {}, collections.Counter()
        files = sorted(glob.glob(f'{a.raw15}/togethercomputer__CoderForge-Preview/trajectories-tokenized_qwencoder/filtered_reward1-*.parquet'))
        for b_, s_ in pool.imap_unordered(coderforge, files):
            st.update(s_)
            for k, v in b_.items():
                if k not in best or len(v) < len(best[k]):
                    best[k] = v
        st['tasks_kept'] = len(best); report['coderforge'] = dict(st); print('SRC coderforge', json.dumps(st), flush=True)
        traj = dict(best)
        best, st = {}, collections.Counter()
        for b_, s_ in pool.imap_unordered(nemo_swe, lines_of(f'{a.raw15}/nvidia__Nemotron-SFT-SWE-v2/data/swe.jsonl', 200)):
            st.update(s_)
            for k, v in b_.items():
                if k not in best or len(v) < len(best[k]):
                    best[k] = v
        st['tasks_kept'] = len(best); report['nemotron_swe'] = dict(st); print('SRC nemotron_swe', json.dumps(st), flush=True)
        docs = list(traj.values()) + list(best.values())
        write('swe16_traj', docs, a.out, report)
        per, st, ag = collections.Counter(), collections.Counter(), []
        for o, s_ in pool.imap_unordered(nemo_agentless, lines_of(f'{a.raw15}/nvidia__Nemotron-SFT-SWE-v2/data/agentless.jsonl', 2000)):
            st.update(s_)
            for k, d in o:
                if per[k] < 2:
                    per[k] += 1; ag.append(d)
                else:
                    st['per_issue_cap'] += 1
        report['nemotron_agentless'] = dict(st); print('SRC nemotron_agentless', json.dumps(st), flush=True)
        write('swe16_agentless', ag, a.out, report)
    json.dump(report, open(f'{a.out}/swe16_traj/report.json', 'w'), indent=1)
    print('TRAJ16_DONE', flush=True)


if __name__ == '__main__':
    main()
