import sys
p, blockf = sys.argv[1], sys.argv[2]
s = open(p).read(); block = open(blockf).read()
anchor = 'grep ROUTERTIE $D/results/router_tie_$STEP.log | cut -c1-700)" >> $D/results/router_tie.log; say "router tie done"; }\n'
assert s.count(anchor) == 1, 'anchor not unique'
assert 'ref_bpb.py' not in s, 'already applied'
open(p, 'w').write(s.replace(anchor, anchor + block))
print('applied')
