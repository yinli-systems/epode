# Runs on pod M: training loss (binned, later run wins after a rollback) and validation BPB of every Saga phase after
# step 35,250 of the main run. Prints one JSON object.
import json, collections
R = '/opt/keyframe-v12-20261106/runs7b/'
def phase(name, W, lo=0):
    bins, val = collections.defaultdict(list), {}
    mx = -1
    for l in open(R + name + '/log.jsonl'):
        try: x = json.loads(l)
        except Exception: continue
        s = x.get('step')
        if s is None or s < lo: continue
        if x.get('event') == 'val':
            for k in [k for k in val if k >= s]: del val[k]
            val[s] = round(x['mean'], 5); continue
        if 'loss' not in x: continue
        if s < mx:                                   # rollback / restart: the later run wins from here on
            for k in [k for k in bins if k >= s // W * W]: del bins[k]
            for k in [k for k in val if k > s]: del val[k]
        mx = s; bins[s // W * W].append(x['loss'])
    return dict(loss=[[k, round(sum(v) / len(v), 5)] for k, v in sorted(bins.items())], val=sorted(val.items()))
out = {'main': phase('main', 250, 35250), 'mid39': phase('mid39', 100), 'stable3': phase('stable3', 250),
       'mid40': phase('mid40', 100), 'mid41': phase('mid41', 250)}
print(json.dumps(out))
