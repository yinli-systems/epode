#!/usr/bin/env python3
"""Check 2 - the chat tokens have training samples, in the right grammar, and only where they belong (CPU, read-only).

Background: in Saga x24q END (id 9, <|reserved_0|>) had norm 2.62, identical to never-used reserved rows; user/assistant
(4/5) were barely trained; Note/Verse/Canto had the same fault. The bases did not stop and copied the prompt.

For the mix of one phase this check
  * counts ids 0 (EOT), 4 user, 5 assistant, 6 system, 9 END (and 7/8 think, informational) per domain;
  * chat domains (names starting chat / ifsyn / kqa_chat): every END is followed by "\\n" and then a role id or EOT,
    every role id is followed by "\\n", #END == #role headers; at least one system turn somewhere in the slice;
  * plain-text domains: no 4/5/6/9 at all (literal control strings in web text become control ids);
  * expected occurrences over the phase: share x phase tokens x (ids per token of the domain) for END, user, assistant
    and system must reach --min-end (default 1e6) / --min-role (2e5 for system).
usage: check_chat_tokens.py --root REELS --mix "a=0.1,..." --tokens 4e10 [--sample-mb 256]
"""
import argparse, glob, json, sys
import numpy as np

EOT, USER, ASSISTANT, SYSTEM, END, NL = 0, 4, 5, 6, 9, 230      # NL = encode('\n') in tok17/bpe65536_r1
CHAT_PREFIXES = ('chat', 'ifsyn', 'kqa_chat')


def scan(d, sample_bytes):
    files = sorted(glob.glob(f'{d}/*.u16'))
    cnt = np.zeros(16, dtype=np.int64); n = 0; total = 0; grammar = 0; ends = roles = 0
    for f in files:
        a = np.memmap(f, dtype=np.uint16, mode='r'); total += len(a)
        s = np.asarray(a[: max(0, sample_bytes // 2 - n)]) if n < sample_bytes // 2 else np.zeros(0, np.uint16)
        if not len(s):
            continue
        n += len(s); cnt += np.bincount(s[s < 16], minlength=16)[:16]
        e = np.flatnonzero(s == END); r = np.flatnonzero(np.isin(s, (USER, ASSISTANT, SYSTEM)))
        e = e[e + 2 < len(s)]; r = r[r + 1 < len(s)]
        grammar += int((s[e + 1] != NL).sum() + (~np.isin(s[e + 2], (USER, ASSISTANT, SYSTEM, EOT))).sum() + (s[r + 1] != NL).sum())
        ends += int((s == END).sum()); roles += int(np.isin(s, (USER, ASSISTANT, SYSTEM)).sum())
    return dict(sampled=n, total=total, counts=cnt, grammar_errors=grammar, end_minus_roles=ends - roles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--mix', required=True); ap.add_argument('--tokens', type=float, required=True)
    ap.add_argument('--sample-mb', type=int, default=256); ap.add_argument('--min-end', type=float, default=1e6)
    ap.add_argument('--min-system', type=float, default=2e5)
    a = ap.parse_args()
    mix = {x.split('=')[0]: float(x.split('=')[1]) for x in a.mix.split(',') if x}
    z = sum(mix.values()); mix = {k: v / z for k, v in mix.items()}
    problems, expect, rows = [], np.zeros(16), []
    for k, share in mix.items():
        s = scan(f'{a.root}/{k}', a.sample_mb << 20); c = s['counts']; chat = k.startswith(CHAT_PREFIXES)
        per_tok = c / max(1, s['sampled']); expect += per_tok * share * a.tokens
        row = dict(domain=k, chat=chat, share=round(share, 5), sampled_tokens=s['sampled'],
                   ids={str(i): int(c[i]) for i in (EOT, USER, ASSISTANT, SYSTEM, 7, 8, END)})
        if chat:
            row.update(grammar_errors=s['grammar_errors'], end_minus_roles=s['end_minus_roles'])
            if min(c[USER], c[ASSISTANT], c[END]) == 0: problems.append(f'{k}: chat domain without user/assistant/END')
            if s['grammar_errors']: problems.append(f'{k}: {s["grammar_errors"]} END/role grammar errors')
            if s['end_minus_roles'] != 0: problems.append(f'{k}: #END != #role headers ({s["end_minus_roles"]:+d})')
        elif c[[USER, ASSISTANT, SYSTEM, END]].sum():
            problems.append(f'{k}: plain-text domain contains control ids {c[[USER, ASSISTANT, SYSTEM, END]].tolist()}')
        rows.append(row)
    exp = {name: float(expect[i]) for name, i in (('eot', EOT), ('user', USER), ('assistant', ASSISTANT), ('system', SYSTEM), ('end', END), ('think', 7))}
    if not any(k.startswith(CHAT_PREFIXES) for k in mix): problems.append('the mix has no chat domain')
    if exp['end'] < a.min_end: problems.append(f'expected END occurrences {exp["end"]:.3g} < {a.min_end:.3g}')
    for r in ('user', 'assistant'):
        if exp[r] < a.min_end: problems.append(f'expected {r} occurrences {exp[r]:.3g} < {a.min_end:.3g}')
    if exp['system'] < a.min_system: problems.append(f'expected system occurrences {exp["system"]:.3g} < {a.min_system:.3g}')
    for r in rows:
        print(json.dumps(r))
    print('EXPECTED_OCCURRENCES', json.dumps({k: f'{v:.3g}' for k, v in exp.items()}))
    for p in problems:
        print('PROBLEM', p)
    print('CHECK_CHAT_TOKENS', 'OK' if not problems else 'FAIL', len(problems))
    sys.exit(0 if not problems else 1)


if __name__ == '__main__':
    main()
