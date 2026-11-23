"""partition_check: dry-run darkroom setup() for this node and verify its file partition is disjoint from another node's build."""
import sys, json, argparse, os
os.environ.setdefault("PYTHONHASHSEED", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import keyframe_darkroom as kd
a = argparse.Namespace(node_rank=int(sys.argv[1]), n_nodes=2, pin=sys.argv[2])
other = json.load(open(sys.argv[3]))["orders"]
order, revs, nc = kd.setup(a)
bad, rep = 0, {}
for n, fl in order.items():
    inter = set(fl) & set(other.get(n, []))
    bad += len(inter)
    rep[n] = (len(fl), len(other.get(n, [])), len(inter))
print(json.dumps(rep)); print("legacy skipped", nc)
print("DISJOINT" if bad == 0 else f"OVERLAP {bad} files")
