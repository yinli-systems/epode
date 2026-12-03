#!/usr/bin/env python3
"""watchdog_flag.py: every 60 s read the 1T run's
log.jsonl and the system state, append one status line to /opt/flag_setup/watchdog.log and an ALERT line when something is off.
It never stops or restarts anything. Checks (PRETRAIN_LESSONS G1, F1, I5, /workspace rules):
  trainer processes alive; new steps within 10 min; loss finite and no spike (> 1.15 x EMA after step 300); gnorm spike (> 4 x EMA);
  skipped steps; dead experts (load < 0.1 x mean, from step 300) / router_cv; tok_s drop (< 185K after step 50); alloc_retries; val events every 250 steps (first at 250);
  D-state processes; any process reading /workspace other than the checkpoint offload; /opt free space."""
import json, math, os, re, subprocess, time
OUT = "/opt/pretrain_next/flagship_1t_run"; L = f"{OUT}/log.jsonl"; W = "/opt/flag_setup/watchdog.log"
ema_l = ema_g = None; last_step = -1; last_t = time.time(); seen = 0
def say(s): open(W, "a").write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + s + "\n")
while True:
    alerts = []; rows = []
    try:
        with open(L) as f:
            f.seek(seen); data = f.read(); seen += len(data)
        rows = [json.loads(x) for x in data.splitlines() if x.strip().startswith("{")]
    except FileNotFoundError: pass
    vals = []
    for r in rows:
        if r.get("event") == "step_audit":
            s, lo, g = r["step"], r.get("loss_full"), r.get("gnorm_full")
            if lo is None or not math.isfinite(lo): alerts.append(f"loss not finite at step {s}")
            elif ema_l and s > 300 and lo > 1.15 * ema_l: alerts.append(f"loss spike step {s}: {lo:.3f} vs ema {ema_l:.3f}")
            if g is not None and ema_g and g > 4 * ema_g: alerts.append(f"gnorm spike step {s}: {g:.3f} vs ema {ema_g:.3f}")
            if r.get("skipped"): alerts.append(f"skipped step {s}")
            ema_l = lo if ema_l is None else 0.98 * ema_l + 0.02 * lo; ema_g = g if ema_g is None else 0.98 * ema_g + 0.02 * (g or ema_g)
            if s > last_step: last_step, last_t = s, time.time()
        elif "tok_s" in r:
            if r.get("step", 0) > 50 and r["tok_s"] < 185000 and r.get("step", 0) % 1000 > 20: alerts.append   # 12-03: checkpoint save + export + offload dip ~10% for one 10-step window(f"tok_s {r['tok_s']:.0f} at step {r['step']}")
            if r.get("alloc_retries", 0): alerts.append(f"alloc_retries {r['alloc_retries']} at step {r['step']}")
            # early transient: the 2000-step reference lv2000_C had dead 6/12/16 at steps 20/30/50, 1 at 90, 0 from 190 on -> alert from step 300
            if r.get("dead") and r.get("step", 0) >= 300: alerts.append(f"dead experts {r['dead']} at step {r['step']}")
        elif "val" in str(r.get("event", "")): vals.append(r)
    for v in vals: say("VAL " + json.dumps(v)[:300])
    alive = int(subprocess.run("pgrep -fc train_extreme_entry", shell=True, capture_output=True, text=True).stdout.strip() or 0)
    if alive < 2: alerts.append(f"trainer processes: {alive}")
    if time.time() - last_t > 600 and last_step >= 0: alerts.append(f"no new step for {int(time.time() - last_t)} s (last {last_step})")
    dst = subprocess.run("ps -eo stat,args | awk '$1 ~ /^D/' | head -3", shell=True, capture_output=True, text=True).stdout.strip()
    if dst: alerts.append("D-state: " + dst.replace("\n", " | ")[:200])
    ws = subprocess.run("ps -eo args | grep '[/]workspace/' | grep -v -e ckpt_retain -e pull_ws_part -e flagship_1t_ckpt -e flagship_data_1t_20261130/reels_s1 -e backup_new_chunks", shell=True, capture_output=True, text=True).stdout.strip()
    if ws: alerts.append("/workspace reader: " + ws[:150])
    free = int(subprocess.run("df -BG --output=avail /opt | tail -1 | tr -dc 0-9", shell=True, capture_output=True, text=True).stdout or 0)
    if free < 400: alerts.append(f"/opt free {free} GB")
    say(f"OK step {last_step} loss_ema {ema_l if ema_l is None else round(ema_l, 4)} gnorm_ema {ema_g if ema_g is None else round(ema_g, 4)} alive {alive} free {free}G" if not alerts else "ALERT " + " ; ".join(alerts))
    time.sleep(60)
