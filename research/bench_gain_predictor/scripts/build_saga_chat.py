"""Build records/saga_chat.jsonl: Saga 7B chat / coder line on pod M (x24q base, 2026-11-26..28).

Sources (all copied read-only from pod M into raw/podM/):
  scores      raw/podM/opt/saga_chat/eval/rows.jsonl (last row per name), GSM_CHAT / stop / loops lines in raw/podM/chatlogs/*.log
  MT / judge  CHAT_SCORE lines (seeds __s2/__s3 averaged with seed 1234) in raw/podM/chatlogs/*.log
  mixes       SRC/PACKED lines (per-source tokens) in raw/podM/chatlogs/*.log, pack meta from pod M /opt/saga_chat/data/pack_*/meta.json
  hparams     local copies saga_loop_code/code/*.sh and pod M /opt/saga_chat/logs/<run>.log (init + last step lines)
  base x24q   raw/podM/opt/saga_loop/eval/base_x24q_ref/summary.json + RESULTS_saga7b_1128.md section 1
"""
import json, re, glob, os, collections

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f'{B}/raw/podM'
LOGS = f'{RAW}/chatlogs'

# ---------- scores ----------
rows = {}
for l in open(f'{RAW}/opt/saga_chat/eval/rows.jsonl'):
    d = json.loads(l); rows[d['name']] = d
REN = {'prompt_level_strict_acc': 'ifeval_ps', 'inst_level_strict_acc': 'ifeval_il', 'prompt_level_loose_acc': 'ifeval_pl',
       'inst_level_loose_acc': 'ifeval_ll'}
gsm_chat, stop, loops, chat = {}, {}, {}, collections.defaultdict(list)
for f in glob.glob(f'{LOGS}/*.log'):
    for l in open(f, errors='ignore'):
        m = re.search(r'GSM_CHAT (\S+) ([\d.]+)', l)
        if m: gsm_chat[m.group(1)] = float(m.group(2))
        m = re.search(r'stop (\S+): \S+ n=541 .*at_cap=\d+ \(([\d.]+)%\) natural_end=([\d.]+)% median_len=(\d+)', l)
        if m: stop[m.group(1)] = (float(m.group(2)), float(m.group(3)), int(m.group(4)))
        m = re.search(r'loops (\S+): \S+ loops (\d+) of 541', l)
        if m: loops[m.group(1)] = int(m.group(2))
        m = re.search(r'CHAT_SCORE (\S+) (\{.*\})', l)
        if m:
            n = m.group(1).split('__')[0]; chat[n].append(json.loads(m.group(2)))

# early tokfix/sft rows from RESULTS / STATUS tables (stop stats measured before the loops/stop printer existed)
MANUAL_STOP = {'sft2_lr1e-4': (22.6, 126), 'dpo2': (20.7, 117), 'sft_lr3e-5': (37.9, None), 'tf_x24q_F1': (20.0, 106),
               'tf_x24q_F2': (24.2, 134)}

def scores(n):
    s = {}
    r = rows.get(n, {})
    for k, v in r.items():
        if isinstance(v, (int, float)): s[REN.get(k, k)] = v
    if n in gsm_chat: s['gsm8k_chat'] = gsm_chat[n]
    if n in stop: s['trunc'], s['stop_rate'], s['median_len'] = stop[n][0], stop[n][1], stop[n][2]
    if n in loops: s['loop_n'] = loops[n]
    if n in MANUAL_STOP and 'trunc' not in s:
        s['trunc'] = MANUAL_STOP[n][0]; s['stop_rate'] = round(100 - MANUAL_STOP[n][0], 1)
        if MANUAL_STOP[n][1] is not None: s['loop_n'] = MANUAL_STOP[n][1]
    if n in chat:
        c = chat[n]
        s['mt_bench'] = round(sum(x['mt_bench'] for x in c) / len(c), 3)
        s['judge'] = round(sum(x['all'] for x in c) / len(c), 3)
        s['judge_n_seeds'] = len(c)
    return s

# ---------- mixes from SRC lines ----------
CAT = {  # source stem -> (domain, style tag)
    'v2_canto_rw_full.clean': ('chat', None), 'v2_canto_if_full.clean': ('if', None), 'v3_canto_if3_new.clean': ('if', None),
    'v3_canto_if3_long.clean': ('if', None), 'teacher_if': ('if', None), 'v5_distill_if_follow.sel': ('if', None),
    'v5_if_lang.clean': ('if', None), 'v6_n3_ifhard.clean': ('if', None), 'v6_n3_iflang.clean': ('if', None),
    'v2_canto_hon.clean': ('safety', None), 'v2_canto_mathcode.clean': ('mathcode', None), 'v4_canto_rlvr.noleak': ('math', 'verified'),
    'mcq.clean': ('knowledge', None), 'v5_distill_math_worked.sel': ('math', 'long'), 'v7_n4_gsm.clean': ('math', 'long'),
    'v7_n4_math.clean': ('math', 'long'), 'v8_n5_gsm.clean': ('math', 'concise'), 'v8_n5_math.clean': ('math', 'concise'),
    'v5_distill_code_kod.sel': ('code', 'kod'), 'v7_n1code_pass': ('code', 'kod'), 'v5_distill_code_sol.sel': ('code', 'other'),
    'v7_n4_code.clean': ('code', 'other'), 'v7_n4_codecomp.clean': ('code', 'completion'),
    'v5_distill_multistep.sel': ('reasoning', None), 'v5_distill_sem_nli.sel': ('reasoning', None), 'v5_distill_items_logic.sel': ('reasoning', None),
    'v5_distill_items_qa.sel': ('knowledge', None), 'v5_distill_items_daily.sel': ('knowledge', None),
    'v5_distill_items_cs.sel': ('knowledge', None), 'v5_distill_items_scimcq.sel': ('knowledge', None),
    'v6_n3_mt.clean': ('multiturn', None), 'replay': ('web', 'replay')}
packs = {}
for f in sorted(glob.glob(f'{LOGS}/*.log')):
    cur = {}
    for i, l in enumerate(open(f, errors='ignore')):
        m = re.search(r'SRC (\S+) (\{.*\})', l)
        if m: cur[m.group(1)] = json.loads(m.group(2)); continue
        m = re.search(r'PACKED \S*/(pack_\w+) (\{.*)', l)
        if m and not m.group(1).endswith('_val') and cur:
            meta = re.search(r'"rows": (\d+).*?"tokens": (\d+)', m.group(2))
            packs[m.group(1)] = dict(src=cur, rows=int(meta.group(1)), tokens=int(meta.group(2)), source=f'podM:/opt/saga_loop/logs/{os.path.basename(f)}:{i+1}')
            cur = {}

def mix_feats(p):
    src = packs[p]['src']; tot = sum(v['tokens'] for v in src.values())
    d = collections.Counter(); st = collections.Counter(); zh = 0
    for k, v in src.items():
        dom, sty = CAT[k]; w = v['tokens'] / tot
        if dom == 'mathcode': d['math'] += w / 2; d['code'] += w / 2; st['code_other'] += w / 2; st['math_mixed'] += w / 2
        else: d[dom] += w
        if dom == 'math': st['math_' + (sty or 'mixed')] += w
        if dom == 'code': st['code_' + sty] += w
        if sty == 'replay': st['replay'] += w
    f = {f'dom_{k}': round(v, 4) for k, v in d.items()}
    f.update({k: round(v, 4) for k, v in st.items()})
    f['tokens'] = packs[p]['tokens']; f['rows'] = packs[p]['rows']
    f['code_style'] = ('chat_explained' if st['code_kod'] > 0.5 * d['code'] else 'mixed') if d['code'] > 0.01 else 'none'
    lm = st['math_long']; cm = st['math_concise']
    f['math_style'] = 'none' if d['math'] < 0.01 else ('long_latex' if lm > cm else 'concise' if cm > lm else 'mixed')
    f['replay_share'] = round(st['replay'], 4)
    f['judge_selected'] = 1 if any(k.endswith('.sel') for k in src) else 0  # v5_distill_*.sel = Skywork RM selected
    f['teacher'] = 'Nemotron-3-Nano-30B (N1/N4/N5) + Qwen3.6-35B-A3B (N3) + older Qwen3-30B canto sets'
    f['verified'] = None; f['on_policy'] = 0
    return f

# ---------- run table ----------
P = 'podM:/opt/saga_chat/logs/{}.log'
SFT_SH = 'local:saga_loop_code/code/{}'
R = [  # run, stage, parent, merge_parents, pack/pairs, hp, notes, extra data
 ('x24q', 'base', None, None, None, {}, 'reference base (1/2+1/2 soup); chat metrics not defined', {}),
 ('sft_lr3e-5', 'sft', 'x24q', None, 'pack_v1', dict(lr=3e-5, emb_lr=1e-5, steps=122, loss='sft'), 'v1 chat data, END token untrained (emb-lr 1e-5)', {'rows': 7790, 'tokens': 31789933}),
 ('sft_lr6e-5', 'sft', 'x24q', None, 'pack_v1', dict(lr=6e-5, emb_lr=1e-5, loss='sft'), 'v1 chat data, END token untrained', {'rows': 7790, 'tokens': 31789933}),
 ('sft_lr1e-4', 'sft', 'x24q', None, 'pack_v1', dict(lr=1e-4, emb_lr=1e-5, loss='sft'), 'v1 chat data, END token untrained', {'rows': 7790, 'tokens': 31789933}),
 ('wise0.5_sft_lr1e-4', 'merge', None, [['x24q', 0.5], ['sft_lr1e-4', 0.5]], None, dict(merge_weight=0.5), 'WiSE-FT with base', {}),
 ('wise0.7_sft_lr1e-4', 'merge', None, [['sft_lr1e-4', 0.7], ['x24q', 0.3]], None, dict(merge_weight=0.7), 'WiSE-FT with base', {}),
 ('sft2_lr1e-4', 'sft', 'x24q', None, 'pack_v2', dict(lr=1e-4, emb_lr=1e-5, steps=180, loss='sft'), 'v2 data (canto-style chat/IF/math/code), END untrained', {'rows': 11472, 'tokens': 46817626}),
 ('dpo2', 'dpo', 'sft2_lr1e-4', None, 'pairs_v2', dict(lr=1e-5, emb_lr=1e-6, steps=50, beta=0.2, loss='apo_zero', epochs=2), '3,747 pairs from sft2 samples, teacher-IF chosen; sft-w 0.2 ul-w 0.5',
  {'rows': 3747, 'dom_if': 0.8, 'dom_chat': 0.2, 'on_policy': 0.5, 'judge_selected': 1}),
 ('tf_x24q_F1', 'tokfix', 'x24q', None, 'pack_v2', dict(lr=1e-4, emb_lr=1e-4, steps=180, loss='sft'), 'fix all special rows (END<-EOT, roles<-words), emb-lr 1e-4, same pack_v2', {'rows': 11472, 'tokens': 46817626}),
 ('tf_x24q_F2', 'tokfix', 'x24q', None, 'pack_v2', dict(lr=1e-4, emb_lr=1e-5, steps=180, loss='sft'), 'fix all special rows, emb-lr 1e-5', {'rows': 11472, 'tokens': 46817626}),
 ('tf_x24q_F3', 'tokfix', 'x24q', None, 'pack_v2', dict(lr=1e-4, emb_lr=1e-5, steps=180, loss='sft'), 'fix END row only; light SFT = chat reference "F3"', {'rows': 11472, 'tokens': 46817626}),
 ('sft3_x24q', 'sft', 'x24q', None, 'pack_v3', dict(lr=1e-4, emb_lr=1e-5, steps=708, loss='sft'), 'SFT v3: N1/N3 distill (RM-selected), incl. KodCode chat code + long-LaTeX math_worked', {}),
 ('dpo3m_x24q', 'dpo', 'sft3_x24q', None, 'dpo/v3m', dict(lr=1e-5, emb_lr=1e-6, steps=90, beta=0.2, loss='apo_zero', epochs=2), 'on-policy math/code correctness pairs + greedy-loop pairs',
  {'rows': 6387, 'dom_math': 0.736, 'dom_code': 0.169, 'dom_antirep': 0.095, 'on_policy': 1, 'verified': 0.9, 'judge_selected': 0}),
 ('v3mp_x24q', 'sft', 'dpo3m_x24q', None, 'pack_v3mp', dict(lr=3e-5, emb_lr=3e-5, steps=499, loss='sft'), 'v3m+: N4 verbose (long LaTeX) math + code incl. KodCode, 25% replay', {}),
 ('dpo4_x24q', 'dpo', 'v3mp_x24q', None, 'dpo/v4', dict(lr=1e-5, emb_lr=1e-6, steps=139, beta=0.2, loss='apo_zero', epochs=2), 'on-policy math/code pairs + loop pairs from v3m+',
  {'rows': 6955, 'dom_math': 0.63, 'dom_code': 0.29, 'dom_antirep': 0.08, 'on_policy': 1, 'verified': 0.9}),
 ('v3mc_x24q', 'sft', 'dpo3m_x24q', None, 'pack_v3mc', dict(lr=3e-5, emb_lr=3e-5, steps=394, loss='sft'), 'v3m-c: N5 concise math + code incl. KodCode, 25% replay', {}),
 ('dpo3mc_x24q', 'dpo', 'v3mc_x24q', None, 'dpo/v3mc', dict(lr=1e-5, emb_lr=1e-6, steps=54, beta=0.2, loss='apo_zero', epochs=2), 'maths-heavy on-policy DPO (4.4k maths of 5k)',
  {'rows': 5053, 'dom_math': 0.87, 'dom_code': 0.03, 'dom_antirep': 0.10, 'on_policy': 1, 'verified': 0.9}),
 ('sft4_x24q', 'sft', 'x24q', None, 'pack_v4', dict(lr=1e-4, emb_lr=1e-4, steps=816, loss='sft'), 'SFT v4 from base: v3 mix minus long math/KodCode-sel, plus N5 concise, v7_n1code_pass (KodCode verified)', {}),
 ('chat1_x24q', 'dpo', 'sft4_x24q', None, 'dpo/v4if', dict(lr=1e-5, emb_lr=1e-6, steps=89, beta=0.2, loss='apo_zero', epochs=2), 'IF DPO: on-policy IFEval-rule verified pairs + loop pairs',
  {'rows': 8755, 'dom_if': 0.93, 'dom_antirep': 0.07, 'on_policy': 1, 'verified': 1}),
 ('chat2_x24q', 'rl', 'chat1_x24q', None, 'dpo/chat5', dict(lr=1e-5, emb_lr=1e-6, steps=111, beta=0.2, loss='apo_zero', epochs=2), 'RLAIF chat quality: judge pairs (chosen mostly teacher), + IF + loop',
  {'rows': 9185, 'dom_chat': 0.66, 'dom_multiturn': 0.66, 'dom_if': 0.27, 'dom_antirep': 0.07, 'on_policy': 0.3, 'judge_selected': 1, 'zh_share': 0.42}),
 ('chat3_x24q', 'rl', 'chat2_x24q', None, 'dpo/chat5b', dict(lr=1e-5, emb_lr=1e-6, steps=108, beta=0.2, loss='apo_zero', epochs=2), 'RLAIF round 2 incl. MT-Bench-type prompts',
  {'rows': 8958, 'dom_chat': 0.65, 'dom_multiturn': 0.65, 'dom_if': 0.28, 'dom_antirep': 0.07, 'on_policy': 0.3, 'judge_selected': 1, 'zh_share': 0.43}),
 ('coder1_x24q', 'sft', 'x24q', None, 'pack_coder1', dict(lr=1e-4, emb_lr=1e-4, steps=421, loss='sft'), 'math/code-only SFT WITH KodCode v7_n1code_pass', {}),
 ('coder1d_x24q', 'dpo', 'coder1_x24q', None, 'dpo/coder1', dict(lr=1e-5, emb_lr=1e-6, steps=63, beta=0.2, loss='apo_zero', epochs=2), 'on-policy math/code pairs',
  {'rows': 5283, 'dom_math': 0.8, 'dom_code': 0.15, 'dom_antirep': 0.05, 'on_policy': 1, 'verified': 0.95}),
 ('coder2_x24q', 'sft', 'x24q', None, 'pack_coder2', dict(lr=1e-4, emb_lr=1e-4, steps=170, loss='sft'), 'same as coder1 WITHOUT KodCode chat code', {}),
 ('coder3_x24q', 'dpo', 'coder2_x24q', None, 'dpo/coder3', dict(lr=1e-5, emb_lr=1e-6, steps=56, beta=0.2, loss='apo_zero', epochs=2), 'on-policy: 4453 math + 336 code + 288 loop',
  {'rows': 5077, 'dom_math': 0.877, 'dom_code': 0.066, 'dom_antirep': 0.057, 'on_policy': 1, 'verified': 0.94}),
 ('coder4_x24q', 'sft', 'coder2_x24q', None, 'pack_coder4', dict(lr=3e-5, emb_lr=3e-5, steps=86, loss='sft'), 'codeup: small concise math/code top-up, 50% replay', {}),
 ('coder4d_x24q', 'dpo', 'coder4_x24q', None, 'dpo/coder4', dict(lr=1e-5, emb_lr=1e-6, steps=34, beta=0.2, loss='apo_zero', epochs=2), 'on-policy code-only pairs 1393 + 122 loop',
  {'rows': 1515, 'dom_code': 0.92, 'dom_antirep': 0.08, 'on_policy': 1, 'verified': 1}),
 ('chat5_x24q', 'sft', 'x24q', None, 'pack_v5', dict(lr=1e-4, emb_lr=1e-4, steps=638, loss='sft', post_dpo_rounds=2), 'Chat v5 = SFT v5 (no code at all, N5 concise math) + IF DPO + RLAIF DPO (2 rounds, chat1/chat2 recipe)', {}),
 ('chat5e32_x24q', 'prune', 'chat5_x24q', None, None, dict(steps=150, loss='sft'), 'one-shot expert prune 44->32/layer (REAP + protection), 150-step SFT + 2 DPO', {'prune_frac': 0.27}),
 ('chat5e24_x24q', 'prune', 'chat5_x24q', None, None, dict(steps=150, loss='sft'), 'one-shot expert prune 44->24/layer', {'prune_frac': 0.45}),
 ('pp_s3', 'prune', 'chat5_x24q', None, None, dict(steps=1650, loss='kd'), 'progressive prune 44->40->36->32 + KD (736M pretrain text + pack_v5 chat)', {'prune_frac': 0.27, 'kd': 1}),
]
MERGES = {'g_sft3_F3_0.7': [['sft3_x24q', 0.7], ['tf_x24q_F3', 0.3]], 'g_sft3_F3_0.5': [['sft3_x24q', 0.5], ['tf_x24q_F3', 0.5]],
          'g_sft3_x24q_0.7': [['sft3_x24q', 0.7], ['x24q', 0.3]], 'g_sft3_x24q_0.5': [['sft3_x24q', 0.5], ['x24q', 0.5]],
          'g_dpo3m_F3_0.7': [['dpo3m_x24q', 0.7], ['tf_x24q_F3', 0.3]], 'g_dpo3m_F3_0.5': [['dpo3m_x24q', 0.5], ['tf_x24q_F3', 0.5]],
          'g_dpo3m_x24q_0.5': [['dpo3m_x24q', 0.5], ['x24q', 0.5]], 'g_dpo3m_v3mp_0.5': [['dpo3m_x24q', 0.5], ['v3mp_x24q', 0.5]],
          'g_dpo3m_chat2_0.5': [['dpo3m_x24q', 0.5], ['chat2_x24q', 0.5]], 'g_dpo3m_chat3_0.5': [['dpo3m_x24q', 0.5], ['chat3_x24q', 0.5]],
          'g_dpo3m6_chat3_4': [['dpo3m_x24q', 0.6], ['chat3_x24q', 0.4]],
          'g3_dpo3m_chat2_chat3': [['dpo3m_x24q', 1 / 3], ['chat2_x24q', 1 / 3], ['chat3_x24q', 1 / 3]],
          'g_coder2_F3_0.5': [['coder2_x24q', 0.5], ['tf_x24q_F3', 0.5]]}
for n, mp in MERGES.items():
    R.append((n, 'merge', None, mp, None, dict(merge_weight=mp[0][1]), 'weight-space soup (linear)', {}))

base = json.load(open(f'{RAW}/opt/saga_loop/eval/base_x24q_ref/summary.json'))
X24 = {'avg8': base.get('avg8', 70.89), 'mmlu': base.get('mmlu', 55.38), 'mmlu_pro': base.get('mmlu_pro', 32.87),
       'gsm8k': 65.35, 'humaneval': 34.76, 'humaneval_plus': 29.88, 'mbpp': 44.6, 'mbpp_plus': 57.41, 'cmmlu': 47.05, 'ceval': 45.99, 'math': 32.78}

out = []
for n, stage, parent, mp, pk, hp, notes, extra in R:
    s = X24 if n == 'x24q' else scores(n)
    data = {}
    src = [f'podM:/opt/saga_chat/eval/rows.jsonl (name={n})']
    if pk and pk in packs:
        data = mix_feats(pk); src.append(packs[pk]['source'])
    data.update(extra)
    if stage == 'dpo' or stage == 'rl':
        data.setdefault('dom_antirep', 0)
    if n in stop or n in loops: src.append('podM:/opt/saga_loop/logs/*.log (stop/loops/GSM_CHAT lines)')
    if n in chat: src.append('podM:/opt/saga_loop/logs/{chat2,chatsoup,mtnoise,soup2}.log CHAT_SCORE (mean over seeds)')
    if n == 'x24q': src = ['local:RESULTS_saga7b_1128.md:§1', 'podM:/opt/saga_loop/eval/base_x24q_ref/summary.json']
    if stage in ('sft', 'tokfix', 'dpo', 'rl'): src.append(f'podM:/opt/saga_chat/logs/{n}.log (init/steps)')
    out.append(dict(run_id=f'sagachat:{n}', family='saga7b', line='saga_chat', eval_suite='saga_chat_rows', stage=stage,
                    parent=f'sagachat:{parent}' if parent else None,
                    merge_parents=[[f'sagachat:{a}', w] for a, w in mp] if mp else None,
                    chat_ref='sagachat:tf_x24q_F3' if parent == 'x24q' else None,
                    scores=s, data=data, hp=hp, notes=notes, source='; '.join(src)))
os.makedirs(f'{B}/records', exist_ok=True)
with open(f'{B}/records/saga_chat.jsonl', 'w') as fo:
    for r in out: fo.write(json.dumps(r, ensure_ascii=False) + '\n')
print('rows', len(out), 'packs', sorted(packs), 'missing scores', [r['run_id'] for r in out if len(r['scores']) < 3])
