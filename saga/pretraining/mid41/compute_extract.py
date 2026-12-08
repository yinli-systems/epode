# Pod M, read-only: per phase, steps trained (later run wins after a rollback), steps computed in total (including the
# discarded ones), compute seconds (sum of step deltas x 1,048,576 tokens / logged tok/s), wall clock first->last log,
# median tok/s, first/last train loss bin and val BPB. Prints JSON.
import json, statistics
R = '/opt/keyframe-v12-20261106/runs7b/'
TOK = 1048576
def phase(name, lo=None, hi=None):
    rows = []
    for l in open(R + name + '/log.jsonl'):
        try: x = json.loads(l)
        except Exception: continue
        rows.append(x)
    st = [x for x in rows if 'loss' in x and 'step' in x and (lo is None or x['step'] > lo) and (hi is None or x['step'] <= hi)]
    val = [x for x in rows if x.get('event') == 'val' and (lo is None or x['step'] > lo) and (hi is None or x['step'] <= hi)]
    comp = 0.0; computed = 0; prev = None; toks = []
    for x in st:
        if prev is not None and x['step'] > prev['step'] and x.get('tok_s'):
            d = x['step'] - prev['step']; computed += d; comp += d * TOK / x['tok_s']; toks.append(x['tok_s'])
        prev = x
    kept = (st[-1]['step'] - st[0]['step']) if st else 0
    return dict(first_step=st[0]['step'] if st else None, last_step=st[-1]['step'] if st else None, steps_kept=kept, steps_computed=computed,
                compute_h=round(comp / 3600, 2), wall_h=round((st[-1]['time'] - st[0]['time']) / 3600, 2) if st else None,
                median_tok_s=int(statistics.median(toks)) if toks else None,
                loss_first=round(st[0]['loss'], 4) if st else None, loss_last=round(st[-1]['loss'], 4) if st else None,
                val_first=val[0]['mean'] if val else None, val_last=val[-1]['mean'] if val else None)
out = {'main_pretrain_to_35500': phase('main', None, 35500), 'main_decay_35500_39000': phase('main', 35500, 39000),
       'mid39': phase('mid39'), 'stable3_0_8000': phase('stable3', None, 8000), 'stable3_anneal_8000_11000': phase('stable3', 8000, 11000),
       'mid40': phase('mid40'), 'mid41_8000_now': phase('mid41'), 'stable2_stopped': phase('stable2')}
print(json.dumps(out))
