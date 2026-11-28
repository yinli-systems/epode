"""Load records, build (transition x metric) rows, featurize, and add known-pitfall rule features."""
import json, glob, math, os, re
import numpy as np
import pandas as pd
from . import metrics as M

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE_B = {'note0.5b': 0.5, 'verse1.1b': 1.1, 'canto3.3b': 3.3, 'saga7b': 7.07, 'saga2b': 2.0, 'flagship15b6': 15.6}

CANON = {  # raw metric name -> canonical
    'gsm8k_cot:exact_match:strict-match': 'gsm8k', 'gsm8k_cot:exact_match:flexible-extract': 'gsm8k_flex',
    'humaneval:pass@1:create_test': 'humaneval', 'mbpp:pass_at_1:none': 'mbpp', 'if_ps': 'ifeval_ps', 'if_il': 'ifeval_il',
    'ceval-valid': 'ceval', 'c_eval': 'ceval', 'arc_challenge': 'arc_c', 'arc_easy': 'arc_e', 'minerva_math': 'math',
    'humanevalplus': 'humaneval_plus', 'he_plus': 'humaneval_plus', 'mbppplus': 'mbpp_plus', 'loop': 'loop_pct',
    'judge_mt_bench': 'j1_mt_bench', 'judge_zh_chat': 'j1_zh_chat', 'judge_all': 'judge_v1',
}
STAGES = ['pretrain', 'midtrain', 'cpt', 'longctx', 'rope', 'tokfix', 'sft', 'dpo', 'rl', 'merge', 'prune']
NUM_DATA = ['dom_format', 'dom_reading', 'distill_share', 'dom_behavior', 'chosen_longer_share', 'multiturn_pair_share',
            'teacher_rescue_share', 'chosen_on_policy_share', 'later_turn_loss_share', 'dom_math', 'dom_code', 'dom_if', 'dom_chat', 'dom_multiturn', 'dom_knowledge', 'dom_reasoning', 'dom_longctx', 'dom_web',
            'dom_safety', 'dom_persona', 'dom_antirep', 'math_long', 'math_concise', 'code_kod', 'code_completion', 'replay_share',
            'on_policy', 'verified', 'judge_selected', 'judge_selected_long', 'zh_share', 'other_lang_share', 'prune_frac', 'kd']


def load_records(paths=None):
    paths = paths or sorted(glob.glob(f'{HERE}/records/*.jsonl'))
    recs = {}
    for p in paths:
        for i, l in enumerate(open(p)):
            l = l.strip()
            if not l: continue
            r = json.loads(l)
            r['_file'] = os.path.basename(p)
            # duplicates: the pretrain reader re-transcribed E1/E2, RoPE probes, K1 and x24q from the saga_loop_base suite that
            # the saga-loop reader already extracted from the raw eval files (sagak:*); keep the sagak:* copies
            if r['run_id'].startswith('pre:') and r.get('eval_suite') == 'saga_loop_base': continue
            sc = {}
            for k, v in (r.get('scores') or {}).items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v is None or (isinstance(v, float) and math.isnan(v)): continue
                sc[CANON.get(k, k)] = float(v)
            if 'loop_n' in sc and 'loop_pct' not in sc: sc['loop_pct'] = sc['loop_n'] / 541 * 100
            r['scores'] = sc
            recs[r['run_id']] = r
    return recs


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _style_shares(r):
    d = r.get('data') or {}
    k, ml = _f(d.get('code_kod')) or 0.0, _f(d.get('math_long')) or 0.0
    if not k and d.get('code_style') == 'chat_explained': k = _f(d.get('dom_code')) or 0.5
    if not ml and d.get('math_style') == 'long_latex': ml = _f(d.get('dom_math')) or 0.5
    return k, ml


def ancestry(rid, recs, depth=0, seen=None):
    """Max KodCode-style and long-LaTeX-maths share seen by any ancestor (exposure already 'paid' by the parent)."""
    seen = seen or set()
    r = recs.get(rid)
    if r is None or rid in seen or depth > 30: return 0.0, 0.0
    seen.add(rid)
    k, ml = _style_shares(r)
    ps = [a for a, _ in (r.get('merge_parents') or [])] or ([r['parent']] if r.get('parent') else [])
    for p in ps:
        a, b = ancestry(p, recs, depth + 1, seen); k, ml = max(k, a), max(ml, b)
    return k, ml


def run_features(r, recs):
    d = r.get('data') or {}; hp = r.get('hp') or {}
    st = (r.get('stage') or '').lower()
    st = {'cpt': 'cpt', 'anneal': 'midtrain', 'decay': 'midtrain', 'soup': 'merge'}.get(st, st)
    x = {f'st_{s}': float(st == s) for s in STAGES}
    fam = r.get('family') or 'other'
    x['log_size'] = math.log10(SIZE_B.get(fam, 7.0))
    x['small'] = float(SIZE_B.get(fam, 7.0) <= 1.2)
    for k in NUM_DATA:
        v = _f(d.get(k)); x[k] = v if v is not None else 0.0
    x['mix_known'] = float(any(_f(d.get(k)) is not None for k in NUM_DATA if k.startswith('dom_')))
    # style strings -> shares when numeric shares are absent
    cs, ms = d.get('code_style'), d.get('math_style')
    if x['code_kod'] == 0 and cs == 'chat_explained': x['code_kod'] = x['dom_code'] or 0.5
    if x['code_completion'] == 0 and cs == 'completion': x['code_completion'] = x['dom_code'] or 0.5
    if x['math_long'] == 0 and ms == 'long_latex': x['math_long'] = x['dom_math'] or 0.5
    if x['math_concise'] == 0 and ms in ('concise', 'gsm_style'): x['math_concise'] = x['dom_math'] or 0.5
    rl = _f(d.get('reply_len')); x['log_reply_len'] = math.log10(rl) if rl and rl > 0 else 0.0
    x['long_reply'] = float(bool(rl) and rl > 600)
    tok = _f(d.get('tokens')) or _f(hp.get('tokens')); x['log_tokens'] = math.log10(tok) if tok and tok > 0 else 0.0
    steps = _f(hp.get('steps')); x['log_steps'] = math.log10(steps) if steps and steps > 0 else 0.0
    lr = _f(hp.get('lr')); x['log_lr'] = math.log10(lr) if lr and lr > 0 else 0.0
    elr = _f(hp.get('emb_lr')); x['emb_lr_ratio'] = math.log10(elr / lr) if (elr and lr) else 0.0
    beta = _f(hp.get('beta')); x['beta'] = beta or 0.0
    seq = _f(hp.get('seq_len')); x['log_seq'] = math.log2(seq / 4096) if seq and seq > 0 else 0.0
    x['rope_change'] = float(bool(_f(hp.get('rope_theta_change'))) or st == 'rope')
    loss = str(hp.get('loss') or '')
    x['loss_apo'] = float('apo' in loss); x['loss_dpo'] = float(loss == 'dpo' or 'simpo' in loss); x['loss_rft'] = float('rft' in loss or 'grpo' in loss)
    x['dpo_imbalance'] = float(bool(d.get('dpo_refusal_imbalance')) or 'refus' in str(d.get('dpo_pref_imbalance') or '').lower())
    cl = _f(d.get('chosen_longer_share'))
    if cl is not None and cl > 0.6 and (_f(d.get('judge_selected')) or 0) > 0: x['judge_selected_long'] = 1.0
    rj = _f(d.get('rejected_len'))
    x['len_ratio'] = math.log(rl / rj) if (rl and rj and rl > 0 and rj > 0) else 0.0
    x['chosen_short'] = float(cl is not None and cl < 0.25)
    x['post_dpo_rounds'] = _f(hp.get('post_dpo_rounds')) or 0.0
    pid = r.get('parent') or ((r.get('merge_parents') or [['', 0]])[0][0])
    ak, aml = ancestry(pid, recs) if pid else (0.0, 0.0)
    sat = lambda v: min(1.0, v / 0.1)
    x['new_kod'] = max(0.0, sat(x['code_kod']) - sat(ak)) if not r.get('merge_parents') else 0.0
    x['new_mlong'] = max(0.0, sat(x['math_long']) - sat(aml)) if not r.get('merge_parents') else 0.0
    x['anc_kod'], x['anc_mlong'] = sat(ak), sat(aml)
    x['conc_sat'] = sat(x['math_concise'])
    p = recs.get(r.get('parent') or '')
    x['from_base'] = float(bool(p) and (p.get('stage') in ('base', 'pretrain', 'midtrain', 'cpt', 'merge') and r.get('stage') in ('sft', 'tokfix')))
    x['parent_is_soup'] = float(bool(p) and (p.get('stage') == 'merge' or 'soup' in (p.get('notes') or '').lower()))
    mp = r.get('merge_parents') or []
    mp = [(a, 1.0 / len(mp) if w is None else float(w)) for a, w in mp]
    x['merge_w'] = dict(mp).get(r.get('parent'), max((w for _, w in mp), default=0.0)) if mp else 0.0
    x['merge_n'] = float(len(mp))
    x['merge_with_base'] = float(any((recs.get(a) or {}).get('stage') in ('base', 'pretrain', 'midtrain', 'tokfix') for a, _ in mp))
    return x


def build_rows(recs, only=None, predict=False):
    """One row per (transition, metric). predict=True: enumerate metrics from the reference (no child scores needed)."""
    rows = []
    for rid, r in recs.items():
        if only is not None and rid not in only: continue
        st = r.get('stage')
        if st in (None, 'base') or (not r['scores'] and not predict): continue
        mp = r.get('merge_parents')
        if mp:
            mp = [(a, 1.0 / len(mp) if w is None else float(w)) for a, w in mp if a in recs]
            if not mp: continue
            prim = r.get('parent') if r.get('parent') in dict(mp) else max(mp, key=lambda t: t[1])[0]; others = [a for a, _ in mp if a != prim]
        else:
            prim, others = r.get('parent'), []
        if prim not in recs: continue
        P = recs[prim]; alt = recs.get(r.get('chat_ref') or '')
        if P.get('eval_suite') != r.get('eval_suite') and not alt: continue
        xf = run_features(r, recs)
        if predict:
            mets = dict.fromkeys(list(P['scores']) + list((alt or {}).get('scores', {})))
            mets = {m: r['scores'].get(m, np.nan) for m in mets}
        else:
            mets = r['scores']
        for m, v in mets.items():
            t = M.tol(m)
            if t is None or not M.modelled(m): continue
            ref, refsrc = None, 'parent'
            if (P.get('eval_suite') == r.get('eval_suite') or predict) and m in P['scores']: ref = P['scores'][m]
            elif alt and alt.get('eval_suite') == r.get('eval_suite') and m in alt['scores']: ref, refsrc = alt['scores'][m], 'chat_ref'
            if ref is None: continue
            sgn = 1.0 if M.higher_better(m) else -1.0
            z = (v - ref) / t * sgn if v == v else np.nan
            gap = 0.0
            if others:
                ov = [recs[a]['scores'][m] for a in others if m in recs[a]['scores']]
                if ov: gap = (np.mean(ov) - ref) / t * sgn
            rows.append(dict(run_id=rid, parent=prim, family=r.get('family'), line=r.get('line'), suite=r.get('eval_suite'),
                             stage=st, metric=m, group=M.group(m), tol=t, ref=ref, new=v, delta=v - ref, z=z,
                             y=(int(z > 1) - int(z < -1)) if z == z else 0, refsrc=refsrc, merge_gap=gap, src=r.get('source', ''), **xf))
    df = pd.DataFrame(rows)
    df['label'] = df['y'].map({1: 'up', 0: 'flat', -1: 'down'})
    return df


GROUPS = ['multiturn', 'knowledge', 'zh_knowledge', 'commonsense', 'math', 'math_chat', 'code', 'ifeval', 'chat_judge', 'stop', 'repeat', 'longctx', 'lm', 'other']


def add_rules(df):
    """Known measured pitfalls as signed rule features (+ = metric improves). Each is zero unless its condition holds."""
    g = df['group']; m = df['metric']
    is_he = m.str.startswith('humaneval') | m.str.startswith('ev2_humaneval') | m.str.contains('he_')
    know = g.isin(['knowledge', 'zh_knowledge'])
    behav = g.isin(['stop', 'repeat'])
    mt = g.isin(['multiturn'])
    post = df[['st_sft', 'st_dpo', 'st_rl', 'st_tokfix']].sum(axis=1) > 0
    R = pd.DataFrame(index=df.index)
    # 1 KodCode chat-explained code SFT cut Saga HumanEval ~36 -> 28 (coder1 vs coder2)
    R['r_kodcode_he'] = -df['new_kod'] * is_he * (df['log_size'] > 0.8) * (df['st_sft'] + df['st_midtrain'] + df['st_cpt'] + df['st_longctx'] + df['st_rope']).clip(0, 1)
    # 2 long-LaTeX maths distill cut chat GSM8K 3-5; concise N5 restored it
    R['r_longmath_gsmchat'] = -df['new_mlong'] * (m == 'gsm8k_chat')
    R['r_concise_gsmchat'] = df['conc_sat'] * (df['anc_mlong'] + 0.5).clip(0, 1) * (m.isin(['gsm8k_chat']) | (g == 'math'))
    # 3 RoPE / theta change without enough training: MMLU -3, GSM8K -9
    R['r_rope'] = -df['rope_change'] * (know | (g == 'math') | (g == 'commonsense'))
    # 4 long-context / pretraining-text stage collapsed HumanEval to bare `pass` (old K1)
    R['r_lc_code'] = -((df['st_longctx'] + df['st_cpt'] + df['st_midtrain'] + df['st_rope']).clip(0, 1)
                       * ((df['dom_web'] + df['dom_longctx'] + df['dom_knowledge']).clip(0, 1) + (df['log_steps'] > 3.2)).clip(0, 1)) * (g == 'code')
    # 5 SFT stage 1 from a base drops MMLU (Note -3.6, Verse -1.7, Saga ~-1.1)
    big = np.where(df['log_tokens'] > 0, 0.3 + 0.7 * ((df['log_tokens'] - 7.6) / 0.6).clip(0, 1), 1.0)
    R['r_sft1_mmlu'] = -df['from_base'] * m.isin(['mmlu', 'cmmlu', 'ceval']) * big
    # 6 judge-selected long chosen replies hurt small-model stopping / repetition
    pref_or_sft = (df['st_sft'] + df['st_dpo'] + df['st_rl']).clip(0, 1)
    R['r_longchosen_stop'] = -(df['judge_selected_long'] + df['long_reply']).clip(0, 1) * (1 + df['small']) * behav * pref_or_sft
    # 7 soups give ~+1 avg8 (and recover MMLU / HumanEval lost by the fine-tuned parent)
    R['r_soup'] = df['st_merge'] * (g.isin(['commonsense', 'knowledge', 'zh_knowledge', 'code']))
    R['r_merge_gap'] = df['st_merge'] * df['merge_gap'].clip(-6, 6) * (1 - df['merge_w']).clip(0, 1)
    # 7b continued training from a soup loses the soup bonus first (x24q ingredients 69.5-69.9 avg8)
    R['r_soup_parent'] = -df['parent_is_soup'] * (1 - df['st_merge']) * (g == 'commonsense')
    # 8 imbalanced factual DPO -> refusals -> knowledge QA / judge down
    R['r_dpo_imbalance'] = -df['dpo_imbalance'] * (m.str.contains('fact|simpleqa|triviaqa|^nq').astype(float) + 0.3 * (g == 'chat_judge'))
    # 6b short-chosen anti-repetition rounds reach stop ~99 but cut IFEval (Note 27 -> 24.6, Verse 43 -> 37): under-writing
    R['r_shortchosen_if'] = -df['chosen_short'] * (g.isin(['ifeval', 'multiturn']))
    # 9 on-policy anti-repetition / greedy-loop pairs -> fewer loops, fewer replies at the cap
    R['r_antirep'] = df['dom_antirep'].clip(0, 1) * 5 * df['on_policy'].clip(0, 1) * behav
    # 10 IF-verified data / IF DPO -> IFEval up
    R['r_if'] = (df['dom_if'] * (0.5 + df['verified'].clip(0, 1))) * (g == 'ifeval')
    # 11 maths-heavy DPO lowered chat GSM8K (4.4k maths of 5k pairs)
    R['r_mathdpo'] = -((df['st_dpo'] + df['st_rl']).clip(0, 1) * (df['dom_math'] > 0.8)) * (m == 'gsm8k_chat')
    # 12 expert pruning: everything down, code most
    R['r_prune'] = -df['prune_frac'] * (1 + (g == 'code')) * (1 - 0.5 * df['kd'])
    # 13 more post-training on top of chat models tends to keep MMLU flat-to-down, never up
    R['r_post_know'] = -post.astype(float) * know * 0.3
    return pd.concat([df, R], axis=1)


def design(df, feat_cols=None):
    """Numeric design matrix: transition features + group one-hots + group x key-feature interactions + rules."""
    base = [c for c in df.columns if c.startswith(('st_', 'dom_', 'r_')) or c in NUM_DATA or c in (
        'log_size', 'small', 'log_reply_len', 'long_reply', 'log_tokens', 'log_steps', 'log_lr', 'emb_lr_ratio', 'beta', 'log_seq',
        'rope_change', 'loss_apo', 'loss_dpo', 'loss_rft', 'dpo_imbalance', 'post_dpo_rounds', 'from_base', 'parent_is_soup',
        'merge_w', 'merge_n', 'merge_with_base', 'merge_gap', 'len_ratio', 'chosen_short', 'new_kod', 'new_mlong', 'anc_kod', 'anc_mlong', 'conc_sat')]
    base = sorted(set(base))
    cols = {c: df[c].astype(float).values for c in base}
    for gname in GROUPS:
        gi = (df['group'] == gname).astype(float).values
        cols[f'g_{gname}'] = gi
        for c in ('st_sft', 'st_dpo', 'st_rl', 'st_merge', 'st_prune', 'st_midtrain', 'st_cpt', 'st_longctx', 'st_rope', 'dom_math',
                  'dom_code', 'dom_if', 'dom_chat', 'dom_knowledge', 'dom_web', 'on_policy', 'small', 'from_base', 'log_steps',
                  'merge_gap', 'log_size'):
            if c in df: cols[f'{gname}*{c}'] = gi * df[c].astype(float).values
    X = pd.DataFrame(cols, index=df.index)
    if feat_cols is not None:
        X = X.reindex(columns=feat_cols, fill_value=0.0)
    return X
