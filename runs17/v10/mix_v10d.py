#!/usr/bin/env python3
"""Decay mix v10d (2026-11-15): the decay phase starts early (step S0, D steps, finishes the same day), so the decay mix
is rebuilt from the audited v9 STABLE mix instead of the old KF_DECAY_MIX, which predates mixes v5-v9: it still held
sets the sample reads rejected (cs15_story / cs15_facts / cs15_cf / code15_inst / cs16_webf / obqa15_qasc, unreviewed
cs15_mc / bench_mmlu*), had none of the reading-comprehension, benchmark-layout, Chinese, verified-code sets added since,
and only half of the FineWeb-Edu share (7.5% against 15.5%).

Rules
  base      v9 stable shares (every domain in it passed the v5-v9 audits and is on both pods)
  tilt      per-domain multipliers / fixed shares below (TILT), then all free domains are scaled so the mix sums to 1
  dropped   aqua30, dis30, rev30, law29 (replaced by their cleaned _f36 builds), fc_mmlu_cf, rc_hotpot27
  repeats   consumed tokens = report of mix_v9.py at 30,000 + v9 stable share x steps since; a domain may not pass CAP
            epochs in total, and small sets (< SMALL tokens) may not take more than DCAP further passes in the decay
            (fewer repeats: less verbatim repetition)
usage: mix_v10d.py v9.env mix_v9_report.json S0 D out.env report.json
"""
import json, re, sys
env, rep, S0, D, outp, repp = open(sys.argv[1]).read(), json.load(open(sys.argv[2]))['domains'], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
STEP = 256 * 4096; CAP, DCAP, SMALL = 4.0, 1.0, 300e6
st = {a: float(b) for a, b in (x.split('=') for x in re.search(r'^KF_MIX="([^"]+)"', env, re.M).group(1).split(','))}
tot = sum(st.values()); st = {d: w / tot for d, w in st.items()}
FIX = {   # fixed shares (fractions of the decay mix)
    # FineWeb-Edu 15.5% -> 21%: the two fresh score-4 samples (read < 0.15 passes) carry the breadth
    'fwedu13_v7': 0.060, 'fwedu4_27': 0.075, 'fwedu4b_28': 0.075,
    # general web stays (HellaSwag lever is total general-web share); everyday-life text up a little
    'dclm16f_v7': 0.080, 'dclm13_v7': 0.035, 'life29': 0.020,   # life29: about a quarter spun SEO pages (weakness-session read)
    # papers / Q&A sites down (least related to any target, se16 already read 1.4 times)
    'wiki13_v7': 0.070, 'pes2o16_v7': 0.050, 'sci_pdf_v7': 0.032, 'se16_v8': 0.015,   # third pass: real science text (papers, long documents) back up for science coverage
    # code ~17%: raw code down, verified / execution-checked sets up to their caps
    'code_v7': 0.035, 'swallow_code_v8': 0.036, 'crane_code': 0.058, 'stack_edu_top_v8': 0.030,
    # maths ~15%: worked solutions and Q&A up
    'crane_math_v7': 0.060, 'finemath13_v8': 0.035, 'infimath13_v7': 0.022, 'nccmath16_v7': 0.008,
    'swallow_math_qa_v8': 0.015, 'msol16_r1_v8': 0.015,
    # reading comprehension, multi-step reasoning, instructions
    # (decoded sample read 2026-11-15, 3 docs per domain on pod M)
    'wiki_rcqa_v7': 0.030,                     # clean Wikipedia passage + question + answer
    'synth_qa_v7': 0.006,                      # sample read: unfiltered web passages (one explicit story): cut from 1.34%
    'gen_reason_v8': 0.006,                    # "Okay, so I need to ... Wait ... Hmm" traces: cut from 1.12% (looping style)
    'pg19_28': 0.012, 'wikilead19': 0.008,
    'long30': 0.0013,                          # verified long multi-step solutions: one full pass
    'fc_mmlu_cf': 0.0,                         # context-free cloze items with arbitrary answers ("... is identified as: Jill")
    'aqua30': 0.0, 'dis30': 0.0, 'rev30': 0.0, 'law29': 0.0,       # replaced by the cleaned _f36 builds (NEW below)
    'rc_hotpot27': 0.0,                        # 5% of its passages overlap BoolQ-val / SciQ-test passages (decon36)
}
MULT = [   # multipliers on the stable share for everything not fixed (first match wins)
    # third pass (11:57 UTC): grounded answers, real textbook / medical text, science layouts up; translation and chat tasks down.
    # Rejected after a decoded read (not added): sci15_sol (model-written science answers, unverified), stem_crawl (flashcard
    # and exam-prep pages, opinion pieces), omr_reason / math15_r1 (looping reasoning traces), sci15_qa (bare short answers)
    (r'^ground20$', 3.0), (r'^medtext19$', 3.0), (r'^textbook19$', 4.0),
    (r'^(mmlux23_v8|arcx23|obqa23|phys23_v7|sci_mmlu_bal)$', 2.0),
    (r'^flan_v7$', 0.5), (r'^tulu_sft_v7$', 0.6),
    (r'^(code27_kod|code_he)$', 3.0),                                   # execution-verified code
    (r'^rc_orca27$', 0.5),                                              # noisy AQuA chain-of-thought items inside
    (r'^(rc_narr27|rc_dream27|rc_c327)$', 2.0),                         # reading comprehension
    (r'^(b17_hellaswag_c_v7|b17_winogrande_c|b17_piqa_c|b17_siqa_c|b17_csqa_c)$', 3.0),   # commonsense layouts
    (r'^(b17|b17c|b18)_', 2.0),                                         # every other benchmark layout (train splits)
    (r'^(mmlux23_v8|arcx23|obqa23|phys23_v7|sci_mmlu_bal)$', 1.5),
    (r'^(med30|moral30|var30)$', 3.0),                     # verified rationales (tiny sets, capped below)
    (r'^(tbr19|textbook19)$', 2.0),                                     # textbook questions with worked answers
    (r'^(mathshort19_|gsmmeta19|drill22|logic20)', 1.5),
    (r'^(zhwiki20|zhexam20|zhclue20)$', 1.5),
]
# cleaned builds of the weakness session (2026-11-15, /workspace/kf_data36 -> /opt/data36/out/w<k>, md5-checked, per-worker
# halves): name -> (tokens of the smaller half, decay share). dis36_f36: on-topic distractors, program-verified; aqua30_f36:
# only rationales whose computations all re-compute; rev30_f36: deduplicated; law29_f36: e-mails / phones / pagination removed
NEW = {'rev30_f36': (6614903, 0.0010), 'law29_f36': (41845500, 0.0040), 'dis36_f36': (54142, 0.0002), 'aqua30_f36': (126761, 0.0002)}
for n, (av, sh) in NEW.items():
    rep[n] = dict(avail=av, shared=False, consumed_epochs=0.0); st[n] = 0.0; FIX[n] = sh
tg = {}
for d, w in st.items():
    if d in FIX: tg[d] = FIX[d]
    else:
        m = next((f for p, f in MULT if re.search(p, d)), 1.0)
        tg[d] = w * m
for d in FIX:
    if d not in st: raise SystemExit(f'{d} is not in the v9 stable mix')
K = lambda d: 2 if rep[d].get('shared') else 1
avail = {d: rep[d]['avail'] for d in tg}
cons = {d: rep[d]['consumed_epochs'] * avail[d] + K(d) * st[d] * (S0 - 30000) * STEP for d in tg}   # tokens read so far
DT = D * STEP                                                              # decay tokens per worker
capped = {}
for _ in range(60):
    s = sum(tg.values()); ch = False
    for d in tg:
        if tg[d] <= 0: continue
        fut = K(d) * tg[d] / s * DT
        lim = CAP * avail[d] - cons[d]
        if avail[d] < SMALL: lim = min(lim, DCAP * avail[d])
        if fut > lim * 1.0005:
            capped[d] = round(fut / avail[d], 2); tg[d] *= max(lim, 0) / fut; ch = True
    if not ch: break
tg = {d: w for d, w in tg.items() if w > 1e-9}; s = sum(tg.values()); de = {d: w / s for d, w in tg.items()}
out = {}
for d in sorted(st):
    out[d] = dict(v9_stable=round(st[d], 6), v10_decay=round(de.get(d, 0.0), 6), avail=avail[d], shared=bool(rep[d].get('shared')),
                  read_so_far=round(cons[d] / avail[d], 3), decay_passes=round(K(d) * de.get(d, 0.0) * DT / avail[d], 3),
                  total_passes=round((cons[d] + K(d) * de.get(d, 0.0) * DT) / avail[d], 3))
    if d in capped: out[d]['capped_from_decay_passes'] = capped[d]
mixs = ','.join(f'{d}={w:.6f}' for d, w in de.items())
doc = __doc__.strip().split('usage:')[0].strip()
open(outp, 'w').write('\n'.join([f'# decay mix v10d written by mix_v10d.py: decay from step {S0}, {D} steps; KF_MIX is the decay mix (the launcher runs its "stable" branch with KF_STOP = KF_STEPS so sync v6 works unchanged)'] +
                                ['# ' + l for l in doc.split('\n')] + [f'KF_MIX="{mixs}"', f'KF_DECAY_MIX="{mixs}"']) + '\n')
json.dump(dict(S0=S0, D=D, cap=CAP, decay_cap_small=DCAP, capped=capped, domains=out), open(repp, 'w'), indent=1)
print('MIX_V10D', len(de), 'domains, sum', round(sum(de.values()), 6), 'capped', len(capped))
