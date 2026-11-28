#!/usr/bin/env python3
"""Build bench_gain_predictor/records/saga_loop.jsonl from local copies of the pod-M saga_loop LOG/eval files plus
values read (read-only) from pod M / pod K and saved in this folder. Run with python3 -I."""
import json, os, re, sys

BG = '$HOME/Desktop/Epode-Saga7B/bench_gain_predictor'
EV = f'{BG}/raw/podM/opt/saga_loop/eval'
LOGP = f'{BG}/raw/podM/workspace/saga_loop/LOG.md'
HERE = f'{BG}/raw/podM_saga_loop_extra'   # pack meta + mix strings read (read-only) from pod M / pod K
OUT = f'{BG}/records/saga_loop.jsonl'
LOGS = 'podM:/workspace/saga_loop/LOG.md'
PACKS = json.load(open(f'{HERE}/packs.json'))
LOG = open(LOGP).read().split('\n')


def summ(name):
    return json.load(open(f'{EV}/{name}/summary.json'))


def logrow(name, before=None):
    """last '| name | {...}' row in LOG.md (optionally before a 1-based line number)."""
    best = None
    for i, l in enumerate(LOG, 1):
        if before and i >= before: break
        m = re.match(r'\| (\S+) \| (\{.*\})\s*$', l)
        if m and m.group(1) == name: best = (i, json.loads(m.group(2)))
    return best


CORE = {'gsm8k_cot:exact_match:strict-match': 'gsm8k', 'gsm8k_cot:exact_match:flexible-extract': 'gsm8k_flex',
        'humaneval:pass@1:create_test': 'humaneval', 'mbpp:pass_at_1:none': 'mbpp', 'if_ps': 'ifeval_ps', 'if_il': 'ifeval_il'}
CHAT = re.compile(r'^(judge|judge_n|judge3|j_.*|j3_.*|signoff|endq|abrupt|template|rep4|loop|trunc|copy_prev|opener)$')


EV4 = ('l2_64k', 'r13_fix', 'r16_sem', 'rft0')   # ev4: NIAH/MDQA means include 64k-120k lengths -> renamed


def loop_scores(d, chat_prefix='', ev4=False):
    o = {}
    for k, v in d.items():
        if not isinstance(v, (int, float)): continue
        if k in CORE: o[CORE[k]] = v
        elif CHAT.match(k): o[chat_prefix + k] = v
        elif ev4 and k in ('niah_mean', 'mdqa_mean'): o[k + '_to120k'] = v
        else: o[k] = v                      # avg8 mmlu mmlu_pro niah_* mdqa_* stress_* sem_*
    return o


# ---------------------------------------------------------------- data features from pack meta (loss-token shares)
SRC_DOM = {
    'mt_v4_chat': {'dom_multiturn': 1}, 'r8_mtgen': {'dom_multiturn': 1},
    'logic_chat': {'dom_reasoning': 1}, 'mathcode_chat': {'dom_math': .5, 'dom_code': .5},
    'teacher_if': {'dom_if': 1}, 'rlvr_ifeval': {'dom_if': 1}, 'if_verified': {'dom_if': 1},
    'deep_v2_mastery': {'dom_chat': 1}, 'implied_chat': {'dom_chat': 1}, 'honesty_chat': {'dom_safety': 1},
    'math_sft': {'dom_math': 1}, 'math_sft2': {'dom_math': 1}, 'rft_math': {'dom_math': 1}, 'math_big': {'dom_math': 1},
    'persona_sft': {'dom_persona': 1}, 'code_sft': {'dom_code': 1},
    'r12_sft': {'dom_reasoning': .74, 'dom_chat': .26}, 'r12_rag': {'dom_knowledge': 1},
    'r13': {'dom_reasoning': .72, 'dom_chat': .21, 'dom_knowledge': .07},
    'r16_sem': {'dom_reasoning': 1}, 'rft0': {'dom_reasoning': 1}, 'r14': {'dom_chat': 1},
    'short_web': {'dom_web': 1}, 'short_web2': {'dom_web': 1},
}
VERIFIED = {'rft_math': 1, 'code_sft': 1, 'rlvr_ifeval': 1, 'if_verified': 1, 'rft0': 1, 'r16_sem': 1, 'r12_sft': .74, 'r13': .72}


def dom_of(src):
    if src in SRC_DOM: return SRC_DOM[src]
    if src.startswith(('lc_', 'lc2_', 'lc3_', 'lc32_', 'longdoc', 'long_web', 'books')): return {'dom_longctx': 1}
    raise KeyError(src)


def pack_feats(pack, lineage_srcs=(), new_math=None):
    p = PACKS[pack]; tot = p['loss_tokens']; d = {}; ver = 0.0; rep = 0.0; eff = 0
    for s, (lines, e, tok, lt) in p['sources'].items():
        if not lt: continue
        for k, w in dom_of(s).items(): d[k] = d.get(k, 0) + w * lt / tot
        ver += VERIFIED.get(s, 0) * lt / tot
        if s in lineage_srcs: rep += lt / tot
        eff += e or 0
    feats = {k: round(v, 3) for k, v in sorted(d.items())}
    feats.update(pack_tokens=p['tokens'], pack_loss_tokens=tot, rows=p['rows'], pack_seq=p['seq'], verified=round(ver, 3))
    feats['replay_share'] = round(rep, 3) if lineage_srcs else None
    srcs = set(k for k, v in p['sources'].items() if v[3])
    if 'math_sft2' in srcs or 'math_big' in srcs: ms = 'mixed'
    elif 'math_sft' in srcs or 'rft_math' in srcs: ms = 'long_latex'
    elif 'mathcode_chat' in srcs: ms = None
    else: ms = 'none'
    feats['math_style'] = ms
    feats['code_style'] = 'chat_explained' if 'code_sft' in srcs else (None if 'mathcode_chat' in srcs else 'none')
    if all(v[3] for v in [p['sources'][s] for s in srcs]) and p['sources'] and eff:
        sft_lt = sum(v[3] for s, v in p['sources'].items() if v[3] and not s.startswith(('long_web', 'books', 'short_web')))
        sft_eff = sum((v[1] or 0) for s, v in p['sources'].items() if v[3] and not s.startswith(('long_web', 'books', 'short_web')))
        feats['reply_len'] = round(sft_lt / sft_eff) if sft_eff else None
    return feats


def srcs_of(*packs):
    s = set()
    for p in packs: s |= set(k for k, v in PACKS[p]['sources'].items() if v[3])
    return s


R1, R10, R12, L2 = 'pack_r1_16k', 'pack_r10_32k', 'pack_r12_16k', 'pack_l2_64k'


# ---------------------------------------------------------------- mix-string features (pretrain-style CPT mixes)
def mix_cat(n):
    n = n.lower()
    if n.startswith(('q_fw2_', 'k_fw2_', 'fw2_')): return 'other_lang'
    if any(t in n for t in ('zh_edu', 'wiki_zh', 'zhihu', 'coig', 'edu_zh', 'zhwiki')): return 'zh'
    if any(t in n for t in ('code', 'kod', 'stack_edu')): return 'dom_code'
    if any(t in n for t in ('math', 'gsm', 'numina', 'metam', 'msol', 'omr_', 'multistep')): return 'dom_math'
    if 'if_follow' in n: return 'dom_if'
    if any(t in n for t in ('logic', 'bbh', 'multihop', 'reading', 'commonsense', 'sem_nli', 'drop_', 'rc_orca', 'gen_reason')):
        return 'dom_reasoning'
    if any(t in n for t in ('dclm', 'nemohq', 'nemo_hq', 'fwedu', 'fineweb', 'cc_top', 'cos_web', 'wikihow', 'pg19', 'life29',
                            'rev30', 'cos_stories', 'tulum')): return 'dom_web'
    return 'dom_knowledge'   # wiki, know_hq, textbooks, stackexchange, flan, qa_train, cosmo, mc2m, mcq, tpl_*, race, squad, ...


def mix_feats(path, distill_prefix=None, replay_prefixless=False):
    items = [(a, float(b)) for a, b in (x.split('=') for x in open(path).read().strip().split(','))]
    tot = sum(w for _, w in items); d = {}; zh = ol = dist = repl = 0.0
    for n, w in items:
        c = mix_cat(n); w /= tot
        if c == 'zh':
            zh += w; c = 'dom_chat' if any(t in n for t in ('zhihu', 'coig')) else 'dom_knowledge'
        if c == 'other_lang': ol += w; c = 'dom_web'
        d[c] = d.get(c, 0) + w
        if distill_prefix and n.startswith(distill_prefix): dist += w
        if replay_prefixless and not n.startswith('q_'): repl += w
    f = {k: round(v, 3) for k, v in sorted(d.items())}
    f.update(zh_share=round(zh, 3), other_lang_share=round(ol, 3), n_domains=len(items))
    if distill_prefix: f['distill_share'] = round(dist, 3)
    if replay_prefixless: f['replay_share'] = round(repl, 3)
    return f


# ---------------------------------------------------------------- records
recs = []


def add(**r):
    base = dict(run_id=None, family='saga7b', line='saga_loop', eval_suite='saga_loop_fulleval', stage=None, parent=None,
                merge_parents=None, scores={}, data=None, hp=None, notes='', source='')
    base.update(r); recs.append(base)


def hp16k(lr, emb_lr, steps, warmup=20, seq=16384, accum=16, theta=0, loss='sft', **kw):
    h = dict(lr=lr, emb_lr=emb_lr, steps=steps, seq_len=seq, tokens=steps * accum * seq, loss=loss, epochs=None,
             rope_theta_change=theta, warmup=warmup, batch_tokens=accum * seq)
    h.update(kw); return h


def ep(h, pack):
    h['epochs'] = round(h['tokens'] / PACKS[pack]['tokens'], 2); return h


SL = 'saga_loop_fulleval'
TEACHER = 'Qwen3-30B-A3B-Instruct-FP8 (loop $TEACHER)'

# deep_frontier_v2 (loop baseline)
s = loop_scores(summ('deep_frontier_v2'))
_, t = logrow('deep_frontier_v2', before=232)
s.update({'t07_' + k: v for k, v in loop_scores(t).items() if CHAT.match(k)})
s.update(v1_judge=5.0, v1_j_mt_bench=4.667, v1_j_zh_chat=6.0, gpqa_diamond=33.3, aime_hmmt=0.0, livecodebench=5.0)
add(run_id='sagaloop:deep_frontier_v2', stage='base', scores=s,
    notes='Loop baseline chat model (/opt/saga_deep_p2/runs/deep_frontier_v2/step_000160.pt; its own training not in this LOG). '
          'Canonical judge/rep keys = FastChat-temperature re-eval (13:10); t07_* = old T=0.7 chat eval; v1_* = judge v1 (02:12). '
          'GPQA-d/AIME/LCB from LOG header (protocol not stated). GSM8K flex 9.8 = answer-format artefact.',
    source=f'{LOGS}:2-5;{LOGS}:7-10;{LOGS}:24;{LOGS}:242;podM:/opt/saga_loop/eval/deep_frontier_v2/summary.json')

# r1_lc
s = loop_scores(summ('r1_lc'))
_, t = logrow('r1_lc', before=232)
s.update({'t07_' + k: v for k, v in loop_scores(t).items() if CHAT.match(k)})
s.update(t07_judge3=7.625, t07_j3_mt_bench=7.244, v1_judge=4.571, v1_j_mt_bench=4.8, v1_j_zh_chat=4.0)
d = pack_feats(R1); d.update(teacher=None, on_policy=0, judge_selected=None)
add(run_id='sagaloop:r1_lc', stage='longctx', parent='sagaloop:deep_frontier_v2', scores=s, data=d,
    hp=ep(hp16k(2e-5, 5e-6, 300), R1),
    notes='16k long-ctx SFT: synthetic long multi-turn chains/MDQA/KV/CoQA + multi-turn chat, logic, math/code chat, IF. '
          'HumanEval -2.4, GSM8K +7.0; NIAH barely moves (loss only on ~1% answer tokens). Judge noise (T=0.7, 3 seeds): 8.185/8.165/8.076.',
    source=f'{LOGS}:6;{LOGS}:12-18;{LOGS}:25-26;{LOGS}:85;{LOGS}:88;{LOGS}:243;podM:/opt/saga_loop/runs/r1_lc/log.jsonl;podM:/opt/saga_loop/data/pack_r1_16k/meta.json')

lin1 = srcs_of(R1)
# r23_sft
s = loop_scores(summ('r23_sft'), 't07_')
d = pack_feats('pack_r23_16k', lin1); d.update(teacher=TEACHER + ' (persona 5.8k); NuminaMath 40k = dataset solutions', on_policy=0)
add(run_id='sagaloop:r23_sft', stage='sft', parent='sagaloop:r1_lc', scores=s, data=d,
    hp=ep(hp16k(2e-5, 5e-6, 600), 'pack_r23_16k'),
    notes='Persona 5.8k + 40k NuminaMath (long-LaTeX \\boxed, no "The answer is N." ending) + lc2 + replay; code gen failed so no code. '
          'GSM8K strict -6.7 but flex +11.6 = format shift; HumanEval +3.0; MDQA +5.9. Chat keys are t07 only (never re-run with FastChat temps).',
    source=f'{LOGS}:31-35;{LOGS}:39-43;podM:/opt/saga_loop/data/pack_r23_16k/meta.json')

# r4_dpo
s = loop_scores(summ('r4_dpo'), 't07_')
add(run_id='sagaloop:r4_dpo', stage='dpo', parent='sagaloop:r1_lc', scores=s,
    data=dict(rows=12660, dom_chat=0.713, dom_if=0.095, dom_knowledge=0.149, dom_math=0.036, on_policy=0.526,
              teacher=TEACHER, judge_selected=1, judge_selected_long=None, verified=None, math_style=None, code_style='none',
              dpo_pref_imbalance='chosen from teacher for 4949/6661 on-policy r2 pairs (rejected = r1_lc sample, 2068 rejected loops); '
                                 '6k older off-policy pairs_v2 (fact/en/zh/local/greedy/math/chat)'),
    hp=dict(lr=3.5e-6, emb_lr=1e-6, steps=86, loss='apo_zero', beta=2.5, sft_w=0.3, ul_w=0.65, eos_nll_w=0.15, len_norm=True,
            epochs=1.0, rows_per_step=64, rope_theta_change=0, seq_len=None, tokens=None),
    notes='APO-zero DPO on 12.7k pairs (6.66k on-policy r2 + 6k pairs_v2). reward_acc 0.49->0.81. Created zh single-char loops '
          '("抱抱抱") 0.52%, rep4 1.98 -> not adopted. Domain shares approximate from DPO_MIX counts (r2 IF rows 1206 counted as IF).',
    source=f'{LOGS}:28;{LOGS}:36-38;{LOGS}:44-48;podM:/opt/saga_loop/runs/r4_dpo/log.jsonl')

# m1
s = loop_scores(summ('m1'), 't07_')
add(run_id='sagaloop:m1', stage='merge', parent='sagaloop:r23_sft',
    merge_parents=[['sagaloop:r1_lc', 0.5], ['sagaloop:r23_sft', 0.5]], scores=s,
    hp=dict(merge_weight=0.5, rope_theta_change=0, steps=0),
    notes='Weight average 0.5 r1_lc + 0.5 r23_sft (both theta 1e5). Chat keys t07 only.',
    source=f'{LOGS}:42;{LOGS}:50;{LOGS}:55')

# r5_sft
s = loop_scores(summ('r5_sft'), 't07_')
d = pack_feats('pack_r5_16k', lin1 | srcs_of('pack_r23_16k') - {'math_sft'})
d.update(teacher=TEACHER + ' (persona replay); code_contests verified by execution', on_policy=0.057, math_style=None)
add(run_id='sagaloop:r5_sft', stage='sft', parent='sagaloop:r1_lc', scores=s, data=d,
    hp=ep(hp16k(1.5e-5, 5e-6, 250), 'pack_r5_16k'),
    notes='RFT of r1_lc (1919 own NuminaMath solutions, pass@4 17.7%) + 978 execution-verified code_contests (x2) + 8k math + persona 0.5 + IF + lc2. '
          'LOG calls the math set math_sft2 (GSM-style ending) but pack source is labelled math_sft; math_style=mixed is uncertain. '
          'HumanEval 34.15 (best of loop), GSM8K 60.4; judge3 backfilled at T=0.7.',
    source=f'{LOGS}:61-66;{LOGS}:68-69;podM:/opt/saga_loop/data/pack_r5_16k/meta.json')

# r6_dpo
s = loop_scores(summ('r6_dpo'), 't07_')
add(run_id='sagaloop:r6_dpo', stage='dpo', parent='sagaloop:r1_lc', scores=s,
    data=dict(rows=6660, dom_chat=0.819, dom_if=0.181, on_policy=1, teacher=TEACHER, judge_selected=1, verified=None,
              math_style='none', code_style='none',
              dpo_pref_imbalance='on-policy r2 pairs only; chosen = teacher reply for most pairs (4949/6661), rejected = r1_lc sample'),
    hp=dict(lr=2.5e-6, emb_lr=5e-7, steps=46, loss='apo_zero', beta=2.5, sft_w=0.4, ul_w=0.3, eos_nll_w=0.15, len_norm=True,
            epochs=1.0, rows_per_step=64, rope_theta_change=0, seq_len=None, tokens=None),
    notes='DPO v2: on-policy pairs only, ul-w 0.30, sft-w 0.40. Loops fixed (0.26%) but chat judge 7.94 (-0.25 vs r1_lc at T=0.7); IFEval +0.8.',
    source=f'{LOGS}:65;{LOGS}:71-77;podM:/opt/saga_loop/runs/r6_dpo/log.jsonl')

# r7_lc
s = loop_scores(summ('r7_lc'), 't07_')
d = pack_feats('pack_r7_16k', lin1 | srcs_of('pack_r23_16k', 'pack_r5_16k'))
d.update(teacher=None, on_policy=0)
add(run_id='sagaloop:r7_lc', stage='longctx', parent='sagaloop:r1_lc', scores=s, data=d,
    hp=ep(hp16k(1.5e-5, 5e-6, 500), 'pack_r7_16k'),
    notes='lc3 far-needle synthetic (6k MDQA + 4k KV at 12k-15.5k) + lc2 + rft/code/persona/IF/chat replay. NIAH unchanged (100/60/20/20), '
          'MDQA 37.5; model limit traced to global-layer RoPE theta 1e5 -> motivated r10 ABF.',
    source=f'{LOGS}:67;{LOGS}:79-89;podM:/opt/saga_loop/data/pack_r7_16k/meta.json')

# r10_cpt32
s = loop_scores(summ('r10_cpt32'))
_, t = logrow('r10_cpt32', before=232)
s.update({'t07_' + k: v for k, v in loop_scores(t).items() if CHAT.match(k)})
d = pack_feats(R10, lin1 | srcs_of('pack_r5_16k')); d.update(teacher=None, on_policy=0, dom_longctx_natural_docs=0.749)
add(run_id='sagaloop:r10_cpt32', stage='rope', parent='sagaloop:r1_lc', scores=s, data=d,
    hp=ep(hp16k(1.5e-5, 5e-6, 420, seq=32768, theta=1, loss='lm+sft'), R10) | {'rope_theta_global': '1e5->1e6 (ABF, global layers only)'},
    notes='32k CPT with ABF theta_g 1e5->1e6 on global layers; LM loss on Nemotron-CC-HQ long docs + Gutenberg books + short HQ web, '
          'plus lc32 synthetic + chat/IF/math/code replay. NIAH mean 90 (from 50); costs avg8 -0.67, MMLU -1.9, GSM8K -4.4, IFEval -2.4. '
          'Core metrics measured with ABF-aware wrappers (first LOG row lacked avg8/MMLU; R9 note: plain fast_mc reads theta 1e5 and understates).',
    source=f'{LOGS}:89-99;{LOGS}:101-109;{LOGS}:244;podM:/opt/saga_loop/runs/r10_cpt32/log.jsonl;podM:/opt/saga_loop/data/pack_r10_32k/meta.json')

lin10 = lin1 | srcs_of(R10)
# r11_chat
s = loop_scores(summ('r11_chat'))
_, t = logrow('r11_chat', before=232)
s.update({'t07_' + k: v for k, v in loop_scores(t).items() if CHAT.match(k)})
d = pack_feats('pack_r11_16k', lin10); d.update(teacher=TEACHER + ' (r8_mtgen teacher-simulated multi-turn, x2)', on_policy=0)
add(run_id='sagaloop:r11_chat', stage='sft', parent='sagaloop:r10_cpt32', scores=s, data=d,
    hp=ep(hp16k(1e-5, 5e-6, 200), 'pack_r11_16k') | {'rope_theta_global': '1e6 (inherited)'},
    notes='Chat SFT after r10: teacher multi-turn convs (r8_mtgen, weight 0.5, later judged purple prose) + persona + replay. Recovered GSM8K '
          '(+5.2), IFEval, HumanEval; not avg8/MMLU. Template reuse 20% and loop 1.0-1.6%.',
    source=f'{LOGS}:107;{LOGS}:112;{LOGS}:119-125;{LOGS}:245;podM:/opt/saga_loop/data/pack_r11_16k/meta.json')

# r12_fix
s = loop_scores(summ('r12_fix'))
_, t = logrow('r12_fix', before=232)
s.update({'t07_' + k: v for k, v in loop_scores(t).items() if CHAT.match(k)})
s.update(sem_en_sem=54.9, sem_zh_sem=47.1, sem_bbh=38.5, sem_puzzles=50.2, sem_fix=12.5, sem_all=50.2)
d = pack_feats(R12, lin10 | srcs_of('pack_r11_16k')); d.update(teacher=TEACHER, on_policy=0, judge_selected=1)
add(run_id='sagaloop:r12_fix', stage='sft', parent='sagaloop:r10_cpt32', scores=s, data=d,
    hp=ep(hp16k(1e-5, 5e-6, 110), R12) | {'rope_theta_global': '1e6 (inherited)'},
    notes='Teacher data aimed at r10 failures: 8k gold-verified reasoning CoT (csqa/siqa/logiqa/reclor/strategyqa), 2.8k plain-persona chat/'
          'creative filtered by hard-cap judge >=8, RAG 3.6k with citations, DROP; restarted 220->110 steps (~1.4 ep) to limit memorisation. '
          'Loop winner (IFEval 59.5). sem_* measured 16:58 with the fixed semset.',
    source=f'{LOGS}:111;{LOGS}:113-116;{LOGS}:127-147;{LOGS}:152;{LOGS}:154-155;{LOGS}:246;{LOGS}:260;podM:/opt/saga_loop/data/pack_r12_16k/meta.json')

# m2
s = loop_scores(summ('m2'))
_, t = logrow('m2', before=232)
s.update({'t07_' + k: v for k, v in loop_scores(t).items() if CHAT.match(k)})
add(run_id='sagaloop:m2', stage='merge', parent='sagaloop:r12_fix',
    merge_parents=[['sagaloop:r12_fix', 0.75], ['sagaloop:r1_lc', 0.25]], scores=s,
    hp=dict(merge_weight=0.75, rope_theta_change=None, steps=0),
    notes='0.75 r12_fix (theta_g 1e6) + 0.25 r1_lc (theta 1e5) weight average; which theta the eval used is not logged. '
          'IFEval 60.4 (best ever in loop), MMLU stays low (53.9).',
    source=f'{LOGS}:109;{LOGS}:160;{LOGS}:162-163;{LOGS}:247')

lin12 = lin10 | srcs_of('pack_r11_16k', R12)
# l2_64k
s = loop_scores(summ('l2_64k'), ev4=True)
d = pack_feats(L2, lin12); d.update(teacher=None, on_policy=0)
add(run_id='sagaloop:l2_64k', stage='rope', parent='sagaloop:r12_fix', scores=s, data=d,
    hp=ep(hp16k(1.2e-5, 5e-6, 1200, seq=65536, accum=8, theta=1, loss='lm+sft'), L2) | {'rope_theta_global': '1e6->4e6', 'ckpt_layers': 24},
    notes='64k CPT (cpt2 corpus: long HQ web 71% + short web 18.5% + books 8% + small chat/math/IF replay), theta_g 1e6->4e6, ~630M tokens. '
          'NIAH to 64k (117k 20); judge best (8.37/8.04 FT) and template 1.6%, but GSM8K 60.6->50.9, MMLU -1.2, HumanEval -3.7, avg8 -0.66.',
    source=f'{LOGS}:148-149;{LOGS}:158;{LOGS}:161;{LOGS}:225-236;{LOGS}:250-252;{LOGS}:256-258;podM:/opt/saga_loop/data/pack_l2_64k/meta.json')

linL2 = lin12 | srcs_of(L2)
# r13_fix
s = loop_scores(summ('r13_fix'), ev4=True)
d = pack_feats('pack_r13_16k', linL2); d.update(teacher=TEACHER, on_policy=0, judge_selected=1)
add(run_id='sagaloop:r13_fix', stage='sft', parent='sagaloop:l2_64k', scores=s, data=d,
    hp=ep(hp16k(1e-5, 5e-6, 130), 'pack_r13_16k') | {'rope_theta_global': '4e6 (inherited)'},
    notes='R13 targeted teacher data (empathy 826, zh slang 1202, factual calibration 741, logic puzzles 7146, humor 17; strict judge/verify). '
          'Trained BEFORE the dedup fix: 59% exact duplicates (seed bug) and ~2.8 epochs -> overfit; not adopted. Domain split uses pre-dedup counts.',
    source=f'{LOGS}:167-169;{LOGS}:221;{LOGS}:224;{LOGS}:259;{LOGS}:267-272;{LOGS}:281-282;podM:/opt/saga_loop/data/pack_r13_16k/meta.json')

# r16_sem
s = loop_scores(summ('r16_sem'), ev4=True)
d = pack_feats('pack_r16_16k', linL2 | {'r13'}); d.update(teacher=TEACHER + ' (teacher puzzles, ambiguity MC); datasets gold-labelled', on_policy=0)
add(run_id='sagaloop:r16_sem', stage='sft', parent='sagaloop:l2_64k', scores=s, data=d,
    hp=ep(hp16k(1e-5, 5e-6, 180), 'pack_r16_16k') | {'rope_theta_global': '4e6 (inherited)'},
    notes='Semantic SFT v2 (92.7k gold-verified: WiC/NLI/paraphrase/PAWS-X/XNLI/reading datasets 61.9k, puzzles 18.4k, ambiguity MC 12.4k; '
          'yes/no balanced; ~65% zh) + math (math_sft2 10k, rft_math, math_big 12k). GSM8K +5.5, zh paraphrase/CMRC up, but WiC 24.6 '
          '(answer line missing), template 12.9%, MMLU-Pro -1.4; not adopted.',
    source=f'{LOGS}:269-270;{LOGS}:298-305;{LOGS}:310-312;{LOGS}:315;podM:/opt/saga_loop/data/pack_r16_16k/meta.json')

# rft0
s = loop_scores(summ('rft0'), ev4=True)
d = pack_feats('pack_rft0_16k', linL2); d.update(teacher='self (l2_64k) + ' + TEACHER + ' replay (r12, r14, IF)', on_policy=0.38)
add(run_id='sagaloop:rft0', stage='rl', parent='sagaloop:l2_64k', scores=s, data=d,
    hp=ep(hp16k(5e-6, 3e-6, 60, warmup=8, loss='rft'), 'pack_rft0_16k') | {'rope_theta_global': '4e6 (inherited)'},
    notes='Rejection-sampling FT: 17,370 verified, loop-filtered self answers of l2_64k (math 50% / semantic 48.6% / puzzles 75.7% solved; '
          'split of kept rows by domain not logged, counted as reasoning) + if_verified + math_sft2 + r12/r14 replay; 1.5 epochs. '
          'sem +0.8, WiC format fixed, but IFEval -3.7 (53.6); not adopted.',
    source=f'{LOGS}:316;{LOGS}:324-336;podM:/opt/saga_loop/data/pack_rft0_16k/meta.json')

# ---------------------------------------------------------------- comparison protocol (cmp: lm-eval vLLM, FastChat temps)
CMP = {
    'qwen3_0.6b': dict(fam='ref', mmlu=39.73, arc_c=34.13, hellaswag=47.39, gsm8k=41.47, gsm8k_flex=46.85, ifeval_ps=59.33, ifeval_il=69.06,
                       ifeval_pl=63.22, ifeval_ll=72.3, judge=7.315, j_mt_bench=6.641, j_empathy_en=7.067, j_empathy_zh=7.6, j_zh_chat=8.167,
                       j_rewrite=8.938, judge3=6.973, j3_mt_bench=6.443, j3_empathy_en=5.567, j3_empathy_zh=7.2, j3_zh_chat=8.7, j3_rewrite=8.562,
                       rep4=3.54, loop=0.78, trunc=0.26, copy_prev=13.33, opener=7.3, signoff=12.44, endq=0.78, abrupt=11.14, template=32.8,
                       niah_mean=100.0, mdqa_mean=60.0, mdqa_en_16k=50.0, mdqa_en_31k=60.0,
                       sem_en_sem=53.7, sem_zh_sem=48.5, sem_bbh=41.0, sem_puzzles=35.1, sem_fix=50.0, sem_all=48.7),
    'qwen3_1.7b': dict(fam='ref', mmlu=55.7, arc_c=43.0, hellaswag=60.42, gsm8k=73.24, gsm8k_flex=73.77, ifeval_ps=67.84, ifeval_il=76.26,
                       ifeval_pl=71.16, ifeval_ll=79.14, judge=9.178, j_mt_bench=8.532, j_empathy_en=9.7, j_empathy_zh=9.733, j_zh_chat=9.533,
                       j_rewrite=9.688, judge3=8.97, j3_mt_bench=8.256, j3_empathy_en=9.5, j3_empathy_zh=9.767, j3_zh_chat=9.4, j3_rewrite=9.25,
                       rep4=4.87, loop=0.0, trunc=5.44, copy_prev=7.74, opener=10.6, signoff=12.44, endq=8.55, abrupt=23.06, template=58.06,
                       niah_mean=100.0, mdqa_mean=74.2, mdqa_en_16k=66.7, mdqa_en_31k=63.3,
                       sem_en_sem=66.2, sem_zh_sem=74.7, sem_bbh=48.7, sem_puzzles=64.1, sem_fix=62.5, sem_all=66.5),
    'qwen3_4b_inst': dict(fam='ref', mmlu=70.57, arc_c=58.79, hellaswag=69.17, gsm8k=73.84, gsm8k_flex=78.77, ifeval_ps=83.18, ifeval_il=88.37,
                          ifeval_pl=87.06, ifeval_ll=90.89, judge=9.886, j_mt_bench=9.772, j_empathy_en=10.0, j_empathy_zh=10.0, j_zh_chat=9.933,
                          j_rewrite=9.938, judge3=9.724, j3_mt_bench=9.519, j3_empathy_en=9.933, j3_empathy_zh=9.967, j3_zh_chat=9.9,
                          j3_rewrite=9.562, rep4=2.57, loop=0.0, trunc=18.13, copy_prev=1.7, opener=5.7, signoff=4.15, endq=2.07, abrupt=36.27,
                          template=41.94, niah_mean=100.0, mdqa_mean=86.7, mdqa_en_16k=80.0, mdqa_en_31k=76.7,
                          sem_en_sem=79.8, sem_zh_sem=82.6, sem_bbh=77.5, sem_puzzles=86.7, sem_fix=75.0, sem_all=81.1),
    'saga_r1_lc': dict(fam='saga7b', mmlu=55.33, arc_c=48.98, hellaswag=73.3, gsm8k=60.58, gsm8k_flex=61.41, ifeval_ps=59.89, ifeval_il=71.1,
                       ifeval_pl=63.22, ifeval_ll=73.5, judge=8.043, j_mt_bench=7.577, j_empathy_en=9.467, j_empathy_zh=8.4, j_zh_chat=6.9,
                       j_rewrite=9.125, judge3=7.641, j3_mt_bench=7.179, j3_empathy_en=9.1, j3_empathy_zh=7.6, j3_zh_chat=6.833, j3_rewrite=8.75,
                       rep4=2.06, loop=0.26, trunc=1.81, copy_prev=4.88, opener=3.1, signoff=0.0, endq=2.85, abrupt=3.63, template=8.06),
    'saga_r12_fix': dict(fam='saga7b', mmlu=54.87, arc_c=48.21, hellaswag=72.67, gsm8k=60.2, gsm8k_flex=60.12, ifeval_ps=57.86, ifeval_il=68.94,
                         ifeval_pl=60.63, ifeval_ll=71.82, judge=7.973, j_mt_bench=7.595, j_empathy_en=9.467, j_empathy_zh=8.133, j_zh_chat=7.167,
                         j_rewrite=8.25, judge3=7.67, j3_mt_bench=7.291, j3_empathy_en=9.067, j3_empathy_zh=7.867, j3_zh_chat=6.9, j3_rewrite=8.0,
                         rep4=2.02, loop=0.78, trunc=1.3, copy_prev=3.2, opener=3.1, signoff=0.26, endq=3.11, abrupt=3.63, template=10.22),
    'verse_1b': dict(fam='verse1.1b', mmlu=41.97, arc_c=43.52, hellaswag=55.21, gsm8k=19.33, gsm8k_flex=26.91),
}
CMPNOTE = {
    'qwen3_0.6b': 'Qwen3-0.6B (thinking off) reference.', 'qwen3_1.7b': 'Qwen3-1.7B reference (downloaded 10:27, Apache-2.0).',
    'qwen3_4b_inst': 'Qwen3-4B-Instruct-2507 reference (larger).',
    'saga_r1_lc': 'Same checkpoint as sagaloop:r1_lc, re-measured under the cmp protocol (values differ from saga_loop_fulleval: '
                  'MMLU 55.33 vs 55.75, IFEval 59.9 vs 58.0). NIAH run failed (vLLM init).',
    'saga_r12_fix': 'Same checkpoint as sagaloop:r12_fix under the cmp protocol. NIAH run failed (vLLM init).',
    'verse_1b': 'Epode Verse 1.1B release_1121 chat model; IFEval/NIAH/judge runs failed, only core MC + GSM8K.',
}
for m, v in CMP.items():
    v = dict(v); fam = v.pop('fam')
    add(run_id=f'sagaloop:cmp_{m}', family=fam, eval_suite='saga_loop_cmp', stage='base', scores=v,
        notes=CMPNOTE[m] + ' cmp protocol: lm-eval vLLM MMLU/ARC-C(acc_norm)/HellaSwag(acc_norm)/GSM8K-CoT 8-shot/IFEval + chat gen with '
              'FastChat temps + judge2/judge3 (Qwen3-30B judge); NIAH/MDQA to 31k; sem_* = same fixed semset as the loop.',
        source=f'{LOGS}:117-118;{LOGS}:136;{LOGS}:153;{LOGS}:238;{LOGS}:253;{LOGS}:261-263;podM:/opt/saga_loop/cmp/{m}/;podM:/opt/chat17/chat_eval/judge2_cmp_{m}.json;podM:/opt/saga_loop/eval/{m}/sem.json')

# ---------------------------------------------------------------- K series on the pod-K gate harness
KS = 'saga_k_gate'
PK = 'podK:/opt/k1eval'
MC = {  # fast_mc, acc_norm where it exists (same convention as ev_base avg8)
    'x24q': [70.89, 55.38, 32.87, 72.92, 49.49, 75.93, 78.02, 65.82, 82.26, 45.2, 97.5, 83.0],
    'x24q_tg4e6': [70.79, 52.45, 29.53, 73.22, 48.98, 76.18, 78.4, 65.27, 82.2, 44.6, 97.5, 83.0],
    'x24q_yarn32': [70.78, 52.49, 29.31, 73.04, 49.06, 76.05, 77.91, 65.98, 82.11, 44.6, 97.5, 83.0],
    'x24q_yarn8': [70.79, 53.29, 30.2, 73.13, 49.4, 76.05, 78.24, 65.11, 82.2, 44.8, 97.4, 83.0],
    'k1_s2000': [70.51, 53.41, 31.3, 73.29, 48.55, 76.09, 77.97, 66.3, 81.5, 43.0, 97.4, 83.0],
    'k1_s4000': [70.09, 53.46, 30.21, 72.9, 47.95, 75.63, 77.86, 65.75, 81.9, 41.4, 97.3, 82.0],
    'k1_s8000': [70.07, 53.33, 29.92, 72.77, 48.12, 75.93, 77.86, 65.43, 81.28, 42.0, 97.2, 83.0],
    'kfast2_1000': [69.5, 54.56, 32.62, 72.0, 46.08, 74.62, 76.28, 65.82, 82.17, 42.0, 97.0, 80.0],
    'kfast2_2000': [69.24, 54.68, 32.16, 71.73, 45.82, 73.7, 76.28, 65.67, 81.74, 42.2, 96.8, 81.0],
    'kfast2_3000': [69.16, 54.01, 32.71, 72.15, 46.16, 73.91, 75.57, 65.51, 81.25, 41.6, 97.1, 81.0],
    'kfast2_4000': [69.3, 54.47, 32.85, 71.85, 47.1, 73.91, 75.95, 65.11, 81.9, 41.6, 97.0, 79.0],
    'kfast2_5000': [69.09, 54.58, 32.85, 71.15, 46.84, 74.12, 75.14, 65.04, 81.71, 41.8, 96.9, 79.0],
    'soup2000': [70.04, 55.18, 32.9, 72.53, 47.18, 75.34, 76.93, 66.14, 82.17, 43.0, 97.0, 82.0],
}
MCK = ['avg8', 'mmlu', 'mmlu_pro', 'hellaswag', 'arc_c', 'arc_e', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq', 'copa']
GEN = {  # fulleval7b gsm8k_cot 8-shot (strict, flex), humaneval pass@1, bare-pass count (my regex over humaneval samples), cmmlu, ceval
    'x24q': dict(gsm8k=65.28, humaneval=35.37, cmmlu=46.92, ceval=45.91),
    'x24q_tg4e6': dict(gsm8k=56.25, gsm8k_flex=56.18, humaneval=34.76, he_pass_only=0),
    'k1_s2000': dict(gsm8k=58.53, gsm8k_flex=58.76, humaneval=1.83, he_pass_only=140),
    'k1_s4000': dict(gsm8k=58.23, gsm8k_flex=58.23, humaneval=1.83, he_pass_only=131),
    'k1_s8000': dict(gsm8k=58.76, gsm8k_flex=58.91, humaneval=1.83, he_pass_only=139),
    'kfast2_1000': dict(gsm8k=56.33, gsm8k_flex=56.25, humaneval=33.54, he_pass_only=2),
    'kfast2_2000': dict(gsm8k=55.95, humaneval=31.1),
    'kfast2_3000': dict(gsm8k=56.79, humaneval=31.71),
    'kfast2_4000': dict(gsm8k=57.09, gsm8k_flex=57.77, humaneval=32.93, he_pass_only=1, cmmlu=47.83, ceval=46.14),
    'kfast2_5000': dict(gsm8k=55.5, gsm8k_flex=56.1, humaneval=31.71, he_pass_only=1, cmmlu=47.76, ceval=45.91),
    'soup2000': dict(gsm8k=60.88, gsm8k_flex=61.11, humaneval=34.15, he_pass_only=0),
}


def kscores(n):
    s = dict(zip(MCK, MC[n])); s.update(GEN.get(n, {})); return s


# K1 pack categories (loss-token shares, my classification of pack_k2_16k sources)
k1 = PACKS['pack_k2_16k']; tot = k1['loss_tokens']; kd = {}
KMAP = {'finemath': 'dom_math', 'numina_text': 'dom_math', 'math_sft2': 'dom_math', 'rft_math': 'dom_math', 'kodcode_text': 'dom_code',
        'code_sft': 'dom_code', 'zh_edu': 'dom_knowledge', 'wiki_en': 'dom_knowledge', 'wiki_zh': 'dom_knowledge', 'knowhq': 'dom_knowledge',
        'fineweb_edu': 'dom_web', 'nemo_hq_med': 'dom_web', 'pg19': 'dom_web', 'long_web2': 'dom_web', 'r16_sem': 'dom_reasoning',
        'r12_sft': 'dom_chat', 'r13': 'dom_chat'}
zh = ol = rp = 0
for sname, (_, _, _, lt) in k1['sources'].items():
    c = 'dom_web' if sname.startswith('fw2_') else KMAP[sname]
    kd[c] = kd.get(c, 0) + lt / tot
    if sname in ('zh_edu', 'wiki_zh'): zh += lt / tot
    if sname.startswith('fw2_'): ol += lt / tot
    if sname in ('math_sft2', 'r16_sem', 'r12_sft', 'rft_math', 'r13', 'code_sft'): rp += lt / tot
K1DATA = {k: round(v, 3) for k, v in sorted(kd.items())}
K1DATA.update(pack_tokens=k1['tokens'], rows=k1['rows'], pack_seq=16384, zh_share=round(zh, 3), other_lang_share=round(ol, 3),
              replay_share=round(rp, 3), code_style='completion', math_style='mixed', verified=None, teacher=None, on_policy=0)

add(run_id='sagak:x24q_gate', line='saga_k', eval_suite=KS, stage='base', scores=kscores('x24q'),
    notes='Base x24q (/opt/t18ev/final27/ckpt/x24q.f16.pt, a 1/2+1/2 soup; ingredients avg8 69.5-69.9 / MMLU 54.1-54.7). fast_mc on pod K; '
          'GSM8K/HumanEval are the reference values hard-coded in k_ck_eval.sh (raw x24q_gen run on pod K failed); CMMLU/C-Eval from KZH x24q.',
    source=f'{LOGS}:335;{LOGS}:364-365;{PK}/k1eval.log;{PK}/k_ck_eval.sh;{PK}/zh_eval.out;{PK}/x24q/mc.json')

for n, note, sc in [('x24q_tg4e6', 'global-layer RoPE theta 1e5->4e6, no training', 'theta_g 4e6'),
                    ('x24q_yarn32', 'YaRN x32 on global layers, no training (fast_mc only)', 'YaRN x32'),
                    ('x24q_yarn8', 'YaRN x8 (32k) on global layers, no training (fast_mc only)', 'YaRN x8')]:
    add(run_id=f'sagak:{n}', line='saga_k', eval_suite=KS, stage='rope', parent='sagak:x24q_gate', scores=kscores(n),
        hp=dict(steps=0, tokens=0, rope_theta_change=1, rope_change=sc, lr=None),
        notes=f'x24q weights, {note}. Isolates the pure RoPE-change cost: MMLU -2.1..-2.9, MMLU-Pro -2.7..-3.6, avg8 only -0.1'
              + (', GSM8K -9.0, HumanEval unchanged.' if n == 'x24q_tg4e6' else '.'),
        source=f'{LOGS}:366;{PK}/k1eval.log;{PK}/{n}/mc.json' + (f';{PK}/x24q_tg4e6_gen/gen/summary.json' if n == 'x24q_tg4e6' else ''))

for st in (2000, 4000, 8000):
    add(run_id=f'sagak:k1_know_s{st}', line='saga_k', eval_suite=KS, stage='rope', parent='sagak:x24q_gate', scores=kscores(f'k1_s{st}'),
        data=K1DATA,
        hp=dict(lr=1.5e-5, emb_lr=5e-6, steps=st, tokens=st * 262144, seq_len=16384, batch_tokens=262144, loss='lm',
                rope_theta_change=1, rope_theta_global='1e5->4e6', warmup=100, planned_steps=15000, epochs=round(st * 262144 / k1['tokens'], 3)),
        notes='K1 knowledge CPT from base x24q at 16k with theta_g 4e6 (lc_train, kmix pack_k2_16k: finemath/NuminaMath ~26%, Chinese ~27%, '
              'KodCode q/solution/tests text 8%, wiki/edu/Nemotron, 6% tier-2/3 languages, no QA-format, no DCLM web). HumanEval collapsed to 1.8 '
              f'by step 2000 (bare `pass` answers, he_pass_only counted from samples); GSM8K/MMLU losses mostly = theta change (cf. x24q_tg4e6). '
              'Stopped at ~10300. Eval at theta_g 4e6.',
        source=f'{LOGS}:338;{LOGS}:349-366;{LOGS}:373;{PK}/k1eval.log;{PK}/k1_s{st}/mc.json;{PK}/k1_s{st}_gen/gen/summary.json;'
               'podM:/opt/saga_loop/runs/k1_know/log.jsonl;podM:/opt/saga_loop/data/pack_k2_16k/meta.json')

KF2 = mix_feats(f'{HERE}/mix_k_mix2.txt', replay_prefixless=True)
KF2.update(code_style='completion', math_style='mixed', verified=None, teacher=None, on_policy=0)
KF2v1 = mix_feats(f'{HERE}/mix_k_mix2.v1.txt', replay_prefixless=True)
KF2v1.update(code_style='completion', math_style='mixed', verified=None, teacher=None, on_policy=0)
for st in (1000, 2000, 3000, 4000, 5000):
    d = dict(KF2v1 if st == 1000 else KF2)
    add(run_id=f'sagak:kfast2_s{st}', line='saga_k', eval_suite=KS, stage='cpt', parent='sagak:x24q_gate', scores=kscores(f'kfast2_{st}'),
        data=d,
        hp=dict(lr=1e-4, emb_lr=7.5e-5, flat_lr=3e-5, router_bias_lr=1e-3, steps=st, tokens=st * 1048576, seq_len=4096,
                batch_tokens=1048576, warmup=200, decay_steps=5800, loss='lm', rope_theta_change=0, planned_steps=6000),
        notes='KFAST2 knowledge CPT from x24q at native theta, seq 4096, fast trainer, reels_q mix k_mix2 (Chinese ~18%, other langs ~6.5%, '
              'mid41 replay = non-q_ domains). ' + ('Steps 0-1000 used mix v1 (tgsm41 GSM-style 0.74%). ' if st == 1000 else
              'Resumed from step 1000 with mix v2 (tgsm41 4.0%, metam41 0.6%, msol16 1.0%); steps 0-1000 were mix v1. ') +
              'Every gate below x24q on avg8 (-1.4..-1.8) and GSM8K (-8..-10, shorter sloppier chains); HumanEval -1.8..-4.3 without bare-pass; '
              'CMMLU +0.8. Stopped by user at ~5810; base stays x24q.',
        source=f'{LOGS}:384-395;{LOGS}:1440;{PK}/kfast2_gate.log;{PK}/kfast2_{st}/mc.json;podM:/opt/saga_loop/code/k_mix2.txt;'
               'podM:/opt/saga_loop/code/k_mix2.v1.txt;podM:/opt/saga_loop/logs/kfast2.log')

add(run_id='sagak:kfast2_soup2000', line='saga_k', eval_suite=KS, stage='merge', parent='sagak:kfast2_s2000',
    merge_parents=[['sagak:kfast2_s2000', 0.5], ['sagak:x24q_gate', 0.5]], scores=kscores('soup2000'),
    hp=dict(merge_weight=0.5, steps=0, rope_theta_change=0),
    notes='1/2 KFAST2 step 2000 + 1/2 x24q. Recovers most of the CPT loss (avg8 -0.85, MMLU -0.2, GSM8K -4.4, HumanEval -1.2 vs x24q) '
          'but still fails the gate.',
    source=f'{LOGS}:532;{PK}/kfast2_gate.log;{PK}/soup2000/mc.json;{PK}/soup2000/gen/summary.json')

# ---------------------------------------------------------------- English distill CPT ablations E1/E2 on the pod-M ev_base harness
BS = 'saga_base_fulleval'
BMAP = {'gsm8k_cot': 'gsm8k', 'minerva_math': 'math', 'arc_challenge': 'arc_c', 'arc_easy': 'arc_e', 'ceval-valid': 'ceval'}


def bscores(n):
    return {BMAP.get(k, k): v for k, v in summ(n).items() if isinstance(v, (int, float))}


add(run_id='sagak:x24q_base', line='saga_k', eval_suite=BS, stage='base', scores=bscores('base_x24q_ref'),
    notes='Base x24q re-measured with ev_base.sh on pod M (11-27): avg8 + MMLU/MMLU-Pro (fast_mc), GSM8K 8-shot CoT, Minerva MATH 4-shot, '
          'HumanEval(+)/MBPP(+), CMMLU, C-Eval 5-shot. Same checkpoint as sagak:x24q_gate (different generation harness).',
    source='podM:/opt/saga_loop/eval/base_x24q_ref/summary.json;podM:/opt/saga_loop/logs/en_cpt.log;local:$HOME/Desktop/Epode-Saga7B/STATUS_saga7b_1127.md:52')
for E, share, fixed in (('E1', 0.502, False), ('E2', 0.700, True)):
    d = mix_feats(f'{HERE}/mix_k_mix3_{E}.txt', distill_prefix='en500')
    d.update(code_style='mixed', math_style='mixed', verified=None, on_policy=0, replay_share=round(1 - d['distill_share'], 3),
             teacher='Nemotron-3-Nano-30B NVFP4 (N1 math/multistep/NLI/code/IF; N2 sci-MCQ/multihop/logic) + Qwen3.6-35B-A3B NVFP4 (K knowledge texts)',
             distill_tokens=211_000_000 if E == 'E1' else 294_000_000)
    hp = dict(lr=3e-5, emb_lr=2.25e-5, flat_lr=9e-6, router_bias_lr=3e-4, steps=400, tokens=400 * 1048576, seq_len=4096, batch_tokens=1048576,
              warmup=40, decay_steps=360, loss='lm', rope_theta_change=0)
    fin = f'sagak:encpt_{E}_final'
    add(run_id=fin, line='saga_k', eval_suite=BS, stage='cpt', parent='sagak:x24q_base', scores=bscores(f'base_encpt_{E}_final'),
        data=d, hp=hp,
        notes=f'English 500M-distill CPT ablation {E}: {int(share*100)}% teacher-distilled docs (en500_*: sci MCQ, worked maths (long LaTeX), logic, '
              'KodCode-derived code, how-to, MCQ, multihop, reading, QA, textbooks, IF) + pretrain replay (dclm/nemohq/fwedu/wiki/tgsm41...). '
              + ('Code docs still had `pass` stubs (en500_code_kod): HumanEval 34.8->21.3, he_pass_only 42.' if not fixed else
                 'Uses en500fix_code_kod (pass stubs fixed): HumanEval 26.2, he_pass_only 7.') +
              ' GSM8K +3.4..+4.3, MMLU-Pro +0.8..0.9, but MMLU/avg8 drop -> fails nonreg.',
        source='podM:/opt/saga_loop/logs/en_cpt.log;podM:/opt/saga_loop/logs/nonreg_encpt_*.log;podM:/opt/saga_loop/code/k_mix3_*.txt;'
               f'podM:/opt/saga_loop/eval/base_encpt_{E}_final/summary.json;local:$HOME/Desktop/Epode-Saga7B/STATUS_saga7b_1127.md:39')
    for tag, w in (('soup', 0.5), ('soup30', 0.3)):
        add(run_id=f'sagak:encpt_{E}_{tag}', line='saga_k', eval_suite=BS, stage='merge', parent=fin,
            merge_parents=[[fin, w], ['sagak:x24q_base', round(1 - w, 2)]], scores=bscores(f'base_encpt_{E}_{tag}'),
            hp=dict(merge_weight=w, steps=0, rope_theta_change=0),
            notes=f'{int(w*100)}/{int(round((1-w)*100))} soup of encpt_{E}_final with x24q. Soup restores HumanEval/avg8; '
                  'all six E candidates still fail nonreg (MMLU -0.3..-0.45) -> base stays x24q.',
            source=f'podM:/opt/saga_loop/logs/en_cpt.log;podM:/opt/saga_loop/eval/base_encpt_{E}_{tag}/summary.json;'
                   'local:$HOME/Desktop/Epode-Saga7B/STATUS_saga7b_1127.md:41-50')

# ---------------------------------------------------------------- write
ids = [r['run_id'] for r in recs]
assert len(ids) == len(set(ids)), 'duplicate run_id'
known = set(ids)
for r in recs:
    assert r['parent'] is None or r['parent'] in known, r['parent']
    for p, _ in (r['merge_parents'] or []): assert p in known, p
with open(OUT, 'w') as f:
    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('rows', len(recs))
ms = set()
for r in recs: ms |= set(r['scores'])
print('metrics', len(ms)); print(sorted(ms))
