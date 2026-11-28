#!/usr/bin/env python3
"""Check 6 - the data recipe and the phase configs keep every lesson (CPU, static).

  * each mid / anneal phase: group shares sum to 1; chat share inside recipe targets.chat_share (1-5%);
    Chinese share (zh group + Chinese chat) >= zh_share_min; maths >= math_share_min; code >= code_share_min;
    anneal long-document share >= long_share_anneal_min; Chinese share of the chat slice >= chat_zh_share_min;
  * no domain name contains a banned source (KodCode-style chat code, long-LaTeX maths distills);
  * chat-template domains use a prefix the trainer preflight recognizes (chat / ifsyn / kqa_chat);
  * phase configs: identical architecture AND identical RoPE (rope_theta, rope_theta_global) in every phase - only seq
    may change; rope_theta_global is set (long context trained with a RoPE base fixed at step 0); the anneal seq is
    >= 8192; seq grows monotonically;
  * maths in the chat slice is the concise style (domain named *concise*), reply caps exist for the model.
usage: check_recipe.py RECIPE [--root PRETRAIN_NEXT_DIR]
"""
import argparse, json, os, sys

CHAT_PREFIXES = ('chat', 'ifsyn', 'kqa_chat')
ARCH_KEYS = ('vocab', 'd', 'n_layer', 'n_head', 'n_kv', 'head_dim', 'n_dense', 'dense_ff', 'n_exp', 'top_k', 'exp_ff', 'shared_ff',
             'window', 'global_every', 'softcap', 'rope_theta', 'rope_theta_global')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recipe'); ap.add_argument('--root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    a = ap.parse_args()
    R = json.load(open(a.recipe)); T = R['targets']; bans = R['bans']['source_substrings']; P = []
    info = {}
    for ph, p in R['phases'].items():
        if 'groups' not in p:
            continue
        g = p['groups']; s = sum(v[0] for v in g.values())
        if abs(s - 1) > 1e-6: P.append(f'{ph}: group shares sum to {s:.4f}')
        chat = g.get('chat', [0, {}]); cw = chat[1]; cz = sum(v for k, v in cw.items() if 'zh' in k) / max(1e-9, sum(cw.values()))
        zh = g.get('zh', [0])[0] + chat[0] * cz
        info[ph] = dict(chat=chat[0], zh=round(zh, 4), math=g.get('math', [0])[0], code=g.get('code', [0])[0], long=g.get('long', [0])[0], chat_zh=round(cz, 3))
        lo, hi = T['chat_share']
        if not lo <= chat[0] <= hi: P.append(f'{ph}: chat share {chat[0]} outside [{lo}, {hi}]')
        if zh < T['zh_share_min']: P.append(f'{ph}: Chinese share {zh:.3f} < {T["zh_share_min"]}')
        if g.get('math', [0])[0] < T['math_share_min']: P.append(f'{ph}: maths share below {T["math_share_min"]}')
        if g.get('code', [0])[0] < T['code_share_min']: P.append(f'{ph}: code share below {T["code_share_min"]}')
        if cz < T['chat_zh_share_min']: P.append(f'{ph}: Chinese share of the chat slice {cz:.2f} < {T["chat_zh_share_min"]}')
        if 'anneal' in ph and g.get('long', [0])[0] < T['long_share_anneal_min']: P.append(f'{ph}: long-document share below {T["long_share_anneal_min"]}')
        for grp, (_, ws) in g.items():
            for k in ws:
                if any(b in k.lower() for b in bans): P.append(f'{ph}/{grp}: banned domain {k}')
                if grp == 'chat' and not k.startswith(CHAT_PREFIXES): P.append(f'{ph}: chat domain {k} lacks a chat prefix {CHAT_PREFIXES}')
                if grp != 'chat' and k.startswith(CHAT_PREFIXES): P.append(f'{ph}: {k} looks like a chat domain outside the chat group')
        if not any('concise' in k for k in cw): P.append(f'{ph}: no concise-maths chat domain')
    cfgs = {ph: json.load(open(os.path.join(a.root, p['cfg']))) for ph, p in R['phases'].items()}
    ref_ph = next(iter(cfgs)); ref = cfgs[ref_ph]
    for ph, c in cfgs.items():
        for k in ARCH_KEYS:
            if c.get(k) != ref.get(k): P.append(f'{ph}: cfg {k} = {c.get(k)} differs from {ref_ph} ({ref.get(k)}) - only seq may change between phases')
    if not ref.get('rope_theta_global'): P.append('rope_theta_global not set: long context would need a RoPE change after pretraining')
    seqs = [c['seq'] for c in cfgs.values()]
    if seqs != sorted(seqs): P.append(f'seq not monotonic over phases: {seqs}')
    if seqs[-1] < 8192: P.append(f'last phase trains at {seqs[-1]} < 8192')
    if R.get('model') not in R.get('chat_reply_caps_chars', {}): P.append('no reply-length cap for this model')
    print(json.dumps(dict(phases=info, seq=seqs, rope_theta_global=ref.get('rope_theta_global'))))
    for p in P: print('PROBLEM', p)
    print('CHECK_RECIPE', 'OK' if not P else 'FAIL', len(P))
    sys.exit(0 if not P else 1)


if __name__ == '__main__':
    main()
