#!/usr/bin/env python3
"""Academic multiple-choice questions from nvidia/OpenScience (CC-BY-4.0), rewritten into the exact MMLU templates.

OpenScience questions come with a teacher's worked answer; the final letter is taken from the last \\boxed{X},
"answer is X" or "Answer: X" in that answer, and items without a clear letter are dropped. 10-option items keep the
correct option and 3 others drawn at random, so every item matches MMLU's 4 options. Each question body is checked
against the 13-gram eval index before any template header is added (the header is itself in the index).

Writes sci_mmlu (letter template) and sci_mmlu_cf (cloze template).
usage: build_sci14.py --out /opt/data14/reels --table T --tokenizer J
"""
import argparse, json, os, random, re
import pyarrow.parquet as pq
import build_reels_v12 as B
import build_bench14 as BB

CONFIGS = ['OS-Q3-235B-4', 'OS-Q2.5-32B-4', 'OS-Q2.5-72B-10', 'OS-Q2.5-32B-10']
OPT = re.compile(r'^\s*([A-J])[:.)]\s*(.+?)\s*$')
FINAL = [re.compile(p) for p in (r'\\boxed\{\s*\(?([A-J])\)?\s*\}', r'answer is[:\s]*\(?\**([A-J])\b', r'Answer:\s*\(?\**([A-J])\b')]


def parse(inp, out):
    lines = inp.strip().split('\n')
    opts, qlines = {}, []
    for l in lines:
        m = OPT.match(l)
        if m and (m.group(1) == 'A' or opts):
            opts[m.group(1)] = m.group(2)
        elif not opts:
            qlines.append(l)
    letters = ''.join(sorted(opts))
    if len(letters) < 4 or letters != 'ABCDEFGHIJ'[:len(letters)]:
        return None
    tail = out.split('</think>')[-1]
    gold = None
    for pat in FINAL:
        found = pat.findall(tail)
        if found:
            gold = found[-1]; break
    if gold not in opts:
        return None
    q = ' '.join(l.strip() for l in qlines).strip()
    return (q, [opts[k] for k in letters], letters.index(gold)) if q else None


def four(opts, gold, rng):
    if len(opts) == 4:
        return opts, gold
    others = [i for i in range(len(opts)) if i != gold]
    pick = sorted(rng.sample(others, 3) + [gold])
    return [opts[i] for i in pick], pick.index(gold)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k in ('out', 'table', 'tokenizer'):
        ap.add_argument('--' + k, required=True)
    a = ap.parse_args()
    B.setup(a.tokenizer, a.table, '', '')
    rng = random.Random(20261107)
    stats = {d: dict(tokens=0, bytes=0, docs=0, items=0, unparsed=0, eval_13gram=0, duplicate=0) for d in ('sci_mmlu', 'sci_mmlu_cf')}
    streams = {d: open(f'{a.out}/{d}/sci.u16.tmp', 'wb') for d in stats if os.makedirs(f'{a.out}/{d}', exist_ok=True) is None}
    texts, seen = {d: [] for d in stats}, set()
    for cfg in CONFIGS:
        for row in BB.parquet('nvidia/OpenScience', cfg, 'train'):
            for d in stats:
                stats[d]['items'] += 1
            p = parse(row['input'], row['output'])
            if p is None:
                for d in stats: stats[d]['unparsed'] += 1
                continue
            q, opts, gold = p
            opts, gold = four(opts, gold, rng)
            body = q + '\n' + '\n'.join(opts)
            if B.contaminated(body):
                for d in stats: stats[d]['eval_13gram'] += 1
                continue
            h = B.doc_hash(body)
            if h in seen:
                for d in stats: stats[d]['duplicate'] += 1
                continue
            seen.add(h)
            for d, f in (('sci_mmlu', BB.mmlu_mc), ('sci_mmlu_cf', BB.mmlu_cf)):
                head, text = f('', q, opts, gold)
                texts[d].append(head + text)
                if len(texts[d]) >= 256:
                    B.flush(texts[d], streams[d], [], stats[d])
        print('CONFIG_DONE', cfg, json.dumps(stats['sci_mmlu']), flush=True)
    for d in stats:
        B.flush(texts[d], streams[d], [], stats[d]); streams[d].close()
        os.replace(f'{a.out}/{d}/sci.u16.tmp', f'{a.out}/{d}/sci.u16')
        print('SCI', d, json.dumps(stats[d]), flush=True)
    print('SCI_DONE', flush=True)
