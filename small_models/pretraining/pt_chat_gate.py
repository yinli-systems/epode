#!/usr/bin/env python3
"""Keep chat rows the judge passed, and cap one-line extractive answers so they do not teach the model to be terse.

usage: pt_chat_gate.py <chat_all.jsonl> <chat_all.judge.jsonl> <out.jsonl> [short_share]
"""
import collections, json, random, sys

SHORT_CHARS = 40
pool, verdicts, out = sys.argv[1:4]
share = float(sys.argv[4]) if len(sys.argv) > 4 else .015
passed = {v['uid'] for v in map(json.loads, open(verdicts)) if v['ok']}
long_rows, short_rows = [], []
for line in open(pool):
    r = json.loads(line)
    if r['uid'] in passed:
        (short_rows if len(r['response'].strip()) < SHORT_CHARS else long_rows).append(line)
random.Random(7).shuffle(short_rows)
keep = short_rows[:round(len(long_rows) * share / (1 - share))]
rows = long_rows + keep
random.Random(8).shuffle(rows)
with open(out, 'w') as sink:
    sink.writelines(rows)
print('GATE passed', len(passed), 'long', len(long_rows), 'short', len(short_rows), '->', len(keep), 'written', len(rows), flush=True)
print(collections.Counter((json.loads(x).get('source') or 'unknown')[-28:] for x in rows).most_common(6), flush=True)
