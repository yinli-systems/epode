#!/usr/bin/env python3
"""Chat data v2 -> training conversations ("messages"), with the final quality gate (2026-11-22).
For each gen_v2 output (rewrite / if / honesty): the chosen candidate of every turn becomes the assistant message (no system
prompt, no private hint: those were teacher-side only). A conversation is kept only if
  - every turn has a chosen candidate (IF / honesty: a conversation stops at the first turn without one; turns before it
    are kept if at least one turn passed),
  - every chosen candidate passes acceptable(): no cliche / language / emoji / repetition / leak / truncation fault; for
    rewrites at most a mild length overshoot (penalty <= 0.5); for IF / honesty length and headings follow the constraints, and
  - its weakest turn's reward is not in the bottom --drop-pct percent of that file (absolute quality floor per file).
Failed IF turns (no candidate passed) are written to OUT.rejected.jsonl as preference material (prompt + failing replies).
usage: v2_to_msgs.py IN.jsonl OUT.jsonl [--drop-pct 10]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import if_data

def acceptable(c, is_if):
    """rewrite: penalty 0, or only a mild length overshoot (pen <= 0.5); IF / honesty: length and headings follow the user's
    constraints, so 'long' / 'short' / 'headers' / 'bold_label_list' are not faults there; any other reason (cliche, wrong
    language, emoji, rule line, repetition, leak, truncation) rejects in both"""
    reasons = c.get('why', [])
    soft = ('long', 'short', 'headers', 'bold_label_list') if is_if else ('long',)
    hard = [w for w in reasons if not w.startswith(soft)]
    if hard: return False
    return is_if or c.get('pen', 0) <= 0.5


inp, out = sys.argv[1:3]; pct = float(sys.argv[sys.argv.index('--drop-pct') + 1]) if '--drop-pct' in sys.argv else 10.0
rows = [json.loads(l) for l in open(inp)]
cand, rej, why = [], [], {'no_turn': 0, 'penalty': 0}
nresel = 0
for r in rows:
    msgs, rms, ok = [], [], True
    if len(r['turns']) == 1 and r['turns'][0].get('cons') is not None:
        # single-turn IF / honesty: re-check every candidate with the CURRENT checkers (the abstention checker was fixed
        # after generation on 2026-11-22) and re-pick the best acceptable passing one by reward - 3 x penalty
        t = r['turns'][0]; zh = r.get('lang') == 'zh'
        ok_c = [i for i, c in enumerate(t['cands']) if 'score' in c and acceptable(c, True)
                and all(if_data.check(c['text'], [tuple(x) for x in t['cons']], zh).values())]
        k = max(ok_c, key=lambda i: t['cands'][i]['score']) if ok_c else None
        nresel += k != t.get('chosen'); t['chosen'] = k
    for t in r['turns']:
        k = t.get('chosen')
        if k is None:
            if t.get('cons') is not None:
                rej.append({'id': r['id'], 'src': r['src'], 'lang': r.get('lang'), 'messages': msgs + [{'role': 'user', 'content': t['user']}],
                            'cons': t['cons'], 'rejected': [c['text'] for c in t['cands']]})
            break
        c = t['cands'][k]
        if not acceptable(c, t.get('cons') is not None):
            ok = False; break
        msgs += [{'role': 'user', 'content': t['user']}, {'role': 'assistant', 'content': c['text']}]; rms.append(c['rm'])
    if not ok:
        why['penalty'] += 1; continue
    if not msgs:
        why['no_turn'] += 1; continue
    cand.append((min(rms), {'id': r['id'], 'src': r['src'], 'lang': r.get('lang'), 'messages': msgs, 'min_rm': min(rms)}))
srt = sorted(x for x, _ in cand); floor = srt[int(len(srt) * pct / 100)] if srt else 0
keep = [r for x, r in cand if x >= floor]
with open(out, 'w') as f:
    for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(out + '.rejected.jsonl', 'w') as f:
    for r in rej: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'V2MSGS {inp}: rows {len(rows)} -> kept {len(keep)} (dropped: penalty {why["penalty"]}, no turn {why["no_turn"]}, '
      f'reward floor {floor:.2f} at p{pct:g}: {len(cand) - len(keep)}); rejected IF turns {len(rej)}; re-picked single turns {nresel}')
