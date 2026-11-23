"""CPU test of the hierarchical int8 DiLoCo exchange: 2 nodes (workers {0,1} and {2,3,4}), fake deltas.
Checks: theta bit-identical across nodes, close to the exact fp32 token-weighted outer step, cleanup works."""
import os, sys, shutil, threading, argparse, json, glob
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/workspace/keyframe")
import numpy as np, torch
import keyframe_train as kt
NP, NB = 3_000_017, 23 * 64
torch.manual_seed(0)
base = "/tmp/splice_test"; shutil.rmtree(base, ignore_errors=True)
X = {0: f"{base}/x0", 1: f"{base}/x1"}
for d in X.values(): os.makedirs(d)
nodes = {0: [0, 1], 1: [2, 3, 4]}

def mk(node, lead):
    o = kt.Outer.__new__(kt.Outer)
    o.a = argparse.Namespace(xdir=X[node], node_id=node, n_nodes=2, node_workers=nodes[node], node_lead=lead,
                             outer_mom=0.9, outer_lr=0.7, error_feedback=1, worker_id=None)
    o.np_, o.nb = NP, NB
    o.theta = torch.zeros(NP + NB); o.mom = torch.zeros(NP); o.resid = None
    o.global_tokens, o.ratio, o.my_tokens = 0.0, 5.0, 1.0
    o.decay_start, o.total_tokens, o.finished, o.log = 1e18, 1e18, False, []
    o.ready = threading.Event()
    return o

leads = {0: mk(0, 1), 1: mk(1, 1)}; follower = mk(0, 0)
for rnd in range(3):
    deltas, toks = {}, {}
    for n, ws in nodes.items():
        for w in ws:
            d = torch.randn(NP + NB) * 1e-3 * (1 + w); t = 1e6 * (w + 1)
            deltas[w], toks[w] = d, t
            pth = f"{X[n]}/r{rnd:06d}_w{w}"
            d[:NP].bfloat16().view(torch.int16).numpy().tofile(pth + ".bin"); d[NP:].numpy().tofile(pth + ".buf")
            json.dump(dict(round=rnd, worker=w, tokens=t, decay_now=False, nbytes=2 * NP, time=0), open(pth + ".json", "w"))
    th = [threading.Thread(target=o._exchange, args=(rnd,)) for o in (leads[0], leads[1], follower)]
    for t in th: t.start()
    import time; time.sleep(3)
    for src, dst in ((0, 1), (1, 0)):  # the relay
        for f in glob.glob(f"{X[src]}/r{rnd:06d}_n{src}.*"):
            if not f.endswith(".json"): shutil.copy(f, X[dst])
        shutil.copy(f"{X[src]}/r{rnd:06d}_n{src}.json", X[dst])
    for t in th: t.join()
    T = sum(toks.values())
    exact = sum(deltas[w][:NP].bfloat16().float() * toks[w] / T for w in deltas)
    print(f"round {rnd}: nodes identical {torch.equal(leads[0].theta, leads[1].theta)} follower identical {torch.equal(leads[0].theta, follower.theta)}")
    print("  worker files left:", len(glob.glob(f"{base}/x*/r{rnd:06d}_w*")), "node files r-1 left:", len(glob.glob(f"{base}/x*/r{rnd-1:06d}_n*")))
    # compare first-round step against exact fp32 average
    if rnd == 0:
        ref_mom = exact.clone(); ref = -(exact + 0.9 * ref_mom) * 0.7
        rel = ((leads[0].theta[:NP] - ref).norm() / ref.norm()).item()
        print(f"  rel err vs exact fp32 outer step: {rel:.4f}")
        assert rel < 0.01
    assert torch.equal(leads[0].theta, leads[1].theta) and torch.equal(leads[0].theta, follower.theta)
print("SPLICE_OK")
