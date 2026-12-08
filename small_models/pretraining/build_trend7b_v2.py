#!/usr/bin/env python3
"""Data for the full Saga 7B training-curve chart (2026-11-21): every phase on one axis of tokens trained (billions).

Inputs
  results/data/trend7b_35700.json   two-worker pretraining up to step 35,500 (N and M, 250-step loss bins, val BPB,
                                    avg8 of the two-worker mean, weight averages), unchanged
  <phases json>                     from trend_extract.py on pod M (runs7b/{main,mid39,stable3,mid40,mid41}/log.jsonl:
                                    250-step loss bins (100 for mid39 / mid40), val BPB, later run wins after a rollback)
  avg8 (lm-eval 0.4.13, acc_norm; WinoGrande / BoolQ acc) of the later models: reports/mid39_result.md (vx39, mxs),
                                    /opt/t18ev/stable3_eval/run.log on M (stable3, anneal, mid40), reports/evals_1121 (mid41)
Tokens: 1,048,576 per worker step; one worker until step 2,512, two after, so step s of the main run is
  1,048,576 x (2 s - 2,512) tokens; mid39, stable3, mid40 and mid41 ran on one GPU (1,048,576 tokens per step).
  mid39 starts from vx39 (end of decay, step 39,000), stable3 from mxs, mid40 from xa11 (stable3 step 11,000),
  mid41 from the stable3 step-8,000 state (its steps continue stable3's count).
usage: build_trend7b_v2.py <phases json> > results/data/trend7b_v2.json"""
import json, sys

TOK = 1048576 / 1e9
main_tok = lambda s: TOK * (2 * s - 2512) if s >= 2512 else TOK * s
X39 = main_tok(39000)                      # end of decay (vx39)
XMXS = X39 + 1500 * TOK                    # after mid39 (mxs)
s3 = lambda s: XMXS + s * TOK              # stable3 / mid41 step s
m40 = lambda s: s3(11000) + s * TOK        # mid40 step s (from xa11)

old = json.load(open('results/data/trend7b_35700.json'))
P = json.load(open(sys.argv[1]))
xs = lambda pts, f: [[round(f(s), 4), v] for s, v in pts]

lines = {
    'N': {'loss': xs(old['N']['loss'], main_tok), 'val': xs(old['N']['val'], main_tok), 'label': 'pretraining, worker 0 (N)'},
    'M': {'loss': xs(old['M']['loss'], main_tok) + xs([p for p in P['main']['loss'] if p[0] > old['M']['loss'][-1][0]], main_tok),
          'val': xs(old['M']['val'], main_tok) + xs([p for p in P['main']['val'] if p[0] > old['M']['val'][-1][0]], main_tok),
          'label': 'pretraining and decay, worker 1 (M)'},
    'mid39': {'loss': xs(P['mid39']['loss'], lambda s: X39 + s * TOK), 'val': xs(P['mid39']['val'], lambda s: X39 + s * TOK)},
    'stable3': {'loss': xs([p for p in P['stable3']['loss'] if p[0] <= 8000], s3), 'val': xs([p for p in P['stable3']['val'] if p[0] <= 8000], s3)},
    'mid41': {'loss': xs(P['mid41']['loss'], s3), 'val': xs(P['mid41']['val'], s3)},
    'anneal': {'loss': xs([p for p in P['stable3']['loss'] if p[0] >= 8000], s3), 'val': xs([p for p in P['stable3']['val'] if p[0] >= 8000], s3)},
    'mid40': {'loss': xs(P['mid40']['loss'], m40), 'val': xs(P['mid40']['val'], m40)},
}
# the later single-GPU main line: mid39 -> stable3 (0..8,000) -> mid41 (8,000..), drawn as one line; branches separately
lines['later'] = {k: lines['mid39'][k] + lines['stable3'][k] + lines['mid41'][k] for k in ('loss', 'val')}

avg8 = [[round(main_tok(s), 4), v, k] for s, v, k in old['avg8']]
pts = []                                   # name, x, avg8, kind (single | run_avg | merge | release)
for n, s, v in old['soups']:
    pts.append([n, round(main_tok(s), 4), v, 'release'])
pts += [['vx39', X39, 69.75, 'release'], ['mxs', XMXS, 70.03, 'release']]
for n, s, v in (('s1000', 1000, 68.92), ('s2000', 2000, 67.29), ('s4000', 4000, 68.45), ('s6000', 6000, 67.75), ('s8000', 8000, 68.59),
                ('s11000', 11000, 68.61)):
    pts.append([n, s3(s), v, 'single'])
pts.append(['m1500', m40(1500), 68.44, 'single'])
for n, s, v in (('a4000', 4000, 68.92), ('a6000', 6000, 69.23), ('a8000', 8000, 68.93), ('an11', 11000, 69.19), ('a14000', 14000, 70.06)):
    pts.append([n, s3(s), v, 'run_avg'])
pts.append(['mm40', m40(1500), 68.50, 'run_avg'])
for n, x, v in (('xm6000b', s3(6000), 70.02), ('xba11', s3(11000), 69.92), ('xbm40', m40(1500), 69.72), ('x14a', s3(14000), 70.51)):
    pts.append([n, x, v, 'merge'])
pts += [['xa11', s3(11000), 70.05, 'release'], ['x14m', s3(14000), 70.63, 'release']]
pts = [[n, round(x, 4), v, k] for n, x, v, k in pts]

events = [[round(main_tok(s), 4), lab] for s, lab in old['events']]
events += [[round(X39, 4), 'mid39 (from vx39)'], [round(XMXS, 4), 'stable3 from mxs, LR 6e-4'],
           [round(s3(8000), 4), 'mid41 / anneal branch'], [round(s3(11000), 4), 'mid40 branch']]
json.dump(dict(note=__doc__.split('\n\n')[0], tokens_per_step_b=TOK, x39=round(X39, 4), xmxs=round(XMXS, 4),
               last_mid41_step=P['mid41']['loss'][-1][0], lines=lines, avg8=avg8, points=pts, events=events), sys.stdout)
