#!/usr/bin/env python3
"""Unit test of OuterSync18._pace and the heartbeat thread (sync18_itest cannot reach _pace: with a tiny model the
lateness comes from the transport, not from a peer that is behind). Needs a GPU, a few MB.
usage: pace18_test.py        exit code = number of failed checks"""
import json, os, shutil, sys, tempfile, time
import torch
from outer_sync18 import OuterSync18, put_json, get_json

root = tempfile.mkdtemp(prefix='pace18_'); ev = []; fails = 0
p = [torch.nn.Parameter(torch.randn(70000, device='cuda'))]; b = [torch.zeros(8, device='cuda')]
o = OuterSync18(p, b, root, 0, 2, 125, overlap=24, emit=ev.append, stale=60)
def ok(name, cond, msg=''):
    global fails
    print(('PASS ' if cond else 'FAIL ') + name + (' | ' + str(msg) if msg else ''), flush=True); fails += not cond
def peer(step, age=0, nonce='n1'):
    put_json(f'{root}/hb_w1.json', dict(time=time.time() - age, step=step, attached=True, nonce=nonce, round=0))
def pace(late, step):
    o.late_steps = late; n0 = len(ev); t0 = time.time(); o._pace(step)
    return time.time() - t0, [e for e in ev[n0:] if e.get('event') == 'outer18_paced']

o._fresh('n1'); o.dt = 0.05
peer(1000); s, e = pace(30, 1100)                       # peer 100 behind, round 30 late -> pause 30 steps
ok('peer behind, round late: pauses for the lateness', 1.3 < s < 2.5 and e and e[0]['steps'] == 30, (round(s, 2), e))
peer(1000); s, e = pace(300, 1100)                      # lateness above the cap and above the lag -> lag minus margin = 80 = cap
ok('pause is capped (lag - margin, cap)', 3.5 < s < 5.5 and e and e[0]['steps'] == 80, (round(s, 2), e))
peer(1090); s, e = pace(30, 1100)                       # peer only 10 behind: inside the heartbeat margin -> transport delay, no pause
ok('peer not behind: no pause', s < 0.2 and not e, (round(s, 2), e))
peer(1000, age=400); s, e = pace(30, 1100)              # no fresh view of the peer
ok('stale heartbeat: no pause', s < 0.2 and not e, (round(s, 2), e))
peer(1000, nonce='other'); s, e = pace(30, 1100)
ok('heartbeat of another attach: no pause', s < 0.2 and not e, (round(s, 2), e))
peer(-1); s, e = pace(12, 1100)                         # joiner still compiling (step -1)
ok('joiner before its first step counts as behind', 0.4 < s < 1.2 and e and e[0]['steps'] == 12, (round(s, 2), e))
ok('late_steps is cleared after a decision', o.late_steps == 0)
o.dt = 0.0; peer(1000); s, e = pace(30, 1100)
ok('no step-time estimate yet: no pause', s < 0.2 and not e)
# step-time estimate ignores long gaps
o.dt, o._t_prev, o.detached = 0.0, None, True
for i in range(30):
    o.step(2000 + i); time.sleep(0.02)
time.sleep(0.5); o.step(2031); d1 = o.dt
ok('step time ~0.02 s, a 0.5 s gap is ignored', 0.015 < d1 < 0.04, round(d1, 4))
# heartbeat thread: own file keeps being refreshed without step() calls
o.last_step = 4242; time.sleep(17); hb = get_json(f'{root}/hb_w0.json')
ok('heartbeat thread beats without steps', hb and hb['step'] == 4242 and time.time() - hb['time'] < 16.5, hb)
o.release(); shutil.rmtree(root, ignore_errors=True)
print('PACE18_TEST_DONE fails:', fails); sys.exit(fails)
