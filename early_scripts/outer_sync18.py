"""DiLoCo outer loop v6: the trainer can lose its peer, keep training alone and take the peer back, all without a restart.

Why: twice on 2026-11-10 the shared /workspace mount hung while a trainer read its peer's round files; the trainer
froze, could not be killed and kept its GPU (pods B and A). v6 removes every way the exchange can stop training:

  local files only   the trainer reads and writes round files in a LOCAL directory; a separate relay process
                     (relay18.py) carries them between the pods. A hung transport can only hang the relay.
  no waiting inside  a finished round is applied at the first step after `overlap` at which it is complete. If the
  a round            peer is late the trainer keeps training. Only at the next round boundary, with the previous round
                     still open, does it wait: as long as the peer is alive (fresh heartbeat for this attach, or still
                     joining), at most `grace` seconds. That wait is what keeps a slower or later-started peer within
                     one interval.
  pacing             a worker that is ahead (its peer joined later or is slower) sees the peer's rounds land late; it
                     then pauses at the next boundary for about that many steps (event outer18_paced), so both
                     reach each boundary together and updates land on time for both.
  detach             if the peer's heartbeat is stale (dead peer or dead transport) or `grace` runs out, the trainer
                     drops the round and trains on alone (event outer_detached), keeping all of its own progress.
  attach             a worker that (re)starts asks the running one to attach: attach_req_w<joiner>.json {nonce, time}.
                     At its next step the running trainer lands any update in flight, saves a checkpoint of its live
                     weights, starts a fresh outer loop from exactly those weights (theta = live, momentum and error
                     feedback zero, round 0, exchange subdir a<nonce>/) and answers attach_ack_w<me>.json {nonce, step,
                     ckpt, theta_sha}. The joiner starts from that checkpoint with the same nonce and checks the hash.
                     Both count steps from the same checkpoint, so rounds fall on the same step numbers.
  heartbeat          hb_w<me>.json {time, step, attached, nonce} every 15 s from its own thread (also while the trainer
                     compiles, saves, validates or waits), mirrored by the relay.

Same round math as outer_sync17 (int8 + error feedback, Nesterov outer step, landing in 8 parts). No outer state is
saved: after any restart a worker attaches (the outer momentum restarts from zero, a few rounds to rebuild).

usage (trainer):  outer = OuterSync18(params, buffers, root, worker, 2, every, overlap=24, emit=emit, nonce=..., theta_sha=...)
                  each step:  nonce = outer.poll(step)
                              if nonce: outer.prepare_attach(step); <save checkpoint>; outer.reattach(step, nonce, ckpt_name)
                              outer.step(step)                      at the last step: outer.close(step)
"""
import glob, hashlib, json, os, threading, time
import torch
from outer_sync17 import OuterSync17, pin, put, BLOCK


def put_json(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f)
    os.replace(path + '.tmp', path)


def get_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


class OuterSync18(OuterSync17):
    def __init__(s, params, buffers, root, worker, workers, every, overlap=24, lr=0.7, mom=0.9, emit=print, land=8,
                 nonce='', theta_sha='', grace=1800, stale=300, req_ttl=1800, join=1800):
        s.p, s.b, s.root, s.w, s.n, s.every, s.overlap = list(params), list(buffers), root, worker, workers, every, overlap
        s.lr, s.mom, s.emit, s.land, s.grace, s.stale, s.req_ttl, s.join = lr, mom, emit, max(1, land), grace, stale, req_ttl, join
        s.join_until = 0.0
        s.lag_tol, s.lag_cap, s.lag_margin = 8, 80, 20      # pacing (see _pace): tolerated lateness, longest pause per boundary, heartbeat slack, in steps
        s.late_steps, s.dt, s._t_prev = 0, 0.0, None
        s.timeout, s.save_every = 10 ** 9, 0                    # the boundary logic below decides when a round is given up
        if s.overlap + s.land >= every:
            raise ValueError(f'overlap {overlap} + landing {land} steps must be shorter than the outer interval {every}')
        if workers != 2:
            raise ValueError('OuterSync18 is written for two workers')
        os.makedirs(root, exist_ok=True)
        s.peer_w = 1 - worker
        s.np_ = sum(t.numel() for t in s.p); s.total = s.np_ + sum(t.numel() for t in s.b)
        s.dev = s.p[0].device; nb = -(-s.total // BLOCK); s._reg = []
        P = lambda n, dt=torch.float32: pin(torch.empty(n, dtype=dt), s._reg)
        s.snap = P(s.total); s.diff = P(s.total) if s.land == 1 else None
        s.diff16 = P(s.total, torch.bfloat16) if s.land > 1 else None
        s.landing = 0
        s.q, s.sc = P(s.total, torch.int8), P(nb)
        s.peer = {s.peer_w: (P(s.total, torch.int8), P(nb))}
        s.theta, s.m, s.err = P(s.total), P(s.np_), P(s.total)
        s.pending = None; s.sigs = {}; s.round = 0; s.cancel = threading.Event(); s._old = None
        s.stream = torch.cuda.Stream(device=s.dev)
        s.nonce, s.detached, s.dir, s.peer_seen, s.last_step = '', True, '', False, -1
        s._hb_lock, s._beat_stop = threading.Lock(), threading.Event()
        if nonce:                                               # joiner: started from the checkpoint the peer saved for this nonce
            s._fresh(nonce)
            sha = s.theta_sha()
            if theta_sha and sha != theta_sha:
                raise RuntimeError(f'attach {nonce}: start weights differ from the peer ({sha[:16]} vs {theta_sha[:16]})')
            s.join_until = time.time() + s.stale; s._hb(-1)
            emit(dict(event='outer18_joined', nonce=nonce, theta_sha=sha[:16]))
        else:
            emit(dict(event='outer18_listening', worker=worker))
        threading.Thread(target=s._beat, daemon=True).start()

    # ------------------------------------------------------------------ attach / detach
    def theta_sha(s):
        return hashlib.sha256(memoryview(s.theta.numpy()).cast('B')).hexdigest()

    def _fresh(s, nonce):
        """A new outer loop from the live weights: theta = live, zero momentum and error feedback, round 0, own exchange dir."""
        s.flat_cpu(s.theta); s.m.zero_(); s.err.zero_()
        s.round, s.sigs, s.pending, s.landing, s.late_steps = 0, {}, None, 0, 0
        s.nonce, s.dir, s.detached, s.peer_seen = nonce, f'{s.root}/a{nonce}', False, False
        os.makedirs(s.dir, exist_ok=True); s.cancel.clear()

    def _stop_thread(s):
        s.cancel.set()
        for th in (s.pending['thread'] if s.pending else None, s._old):
            if th is not None and th.is_alive():
                th.join()
        s.pending, s._old = None, None

    def detach(s, step, reason):
        s.cancel.set(); s.detached = True
        s._old = s.pending['thread'] if s.pending else None; s.pending = None
        s.emit(dict(event='outer_detached', step=step, round=s.round, nonce=s.nonce, reason=str(reason)[:200]))
        s._hb(step)

    def poll(s, step):
        """Nonce of a fresh attach request from the peer, or ''."""
        req = get_json(f'{s.root}/attach_req_w{s.peer_w}.json')
        if req and req.get('nonce') and req['nonce'] != s.nonce and abs(time.time() - req.get('time', 0)) < s.req_ttl:
            return str(req['nonce'])
        return ''

    def prepare_attach(s, step):
        """Before the trainer saves the attach checkpoint: nothing of the old loop may still be changing the weights."""
        s._stop_thread()
        if s.landing:
            s._land(all_=True)

    def reattach(s, step, nonce, ckpt):
        t0 = time.time()
        s._fresh(nonce); s.join_until = time.time() + s.join       # the joiner still has to fetch the checkpoint and compile
        sha = s.theta_sha()
        put_json(f'{s.root}/attach_ack_w{s.w}.json', dict(nonce=nonce, step=step, ckpt=ckpt, theta_sha=sha, time=time.time()))
        s.emit(dict(event='outer18_attached', step=step, nonce=nonce, ckpt=ckpt, theta_sha=sha[:16], s=round(time.time() - t0, 1)))
        s._hb(step)

    def _hb(s, step):
        try:
            with s._hb_lock:
                put_json(f'{s.root}/hb_w{s.w}.json', dict(time=time.time(), step=step, attached=not s.detached, nonce=s.nonce, round=s.round))
        except Exception:
            pass

    def _beat(s):
        """Heartbeat every 15 s from its own thread: a trainer that compiles (minutes after a start), saves a checkpoint,
        validates or waits at a boundary is alive, and its peer must see that. (Found by sync18_itest on 2026-11-10: a
        joiner silent during compilation was declared dead and the pair fell apart.) A trainer whose main loop hangs
        keeps beating; the peer then gives up after `grace` at one boundary."""
        while not s._beat_stop.wait(15):
            s._hb(s.last_step)

    def peer_alive(s):
        hb = get_json(f'{s.root}/hb_w{s.peer_w}.json'); now = time.time()
        if hb and hb.get('nonce') == s.nonce:
            s.peer_seen = True                                  # the peer has started in this attach: from now on only its heartbeat counts
            return now - hb.get('time', 0) <= s.stale
        return not s.peer_seen and now < s.join_until           # no heartbeat for this attach yet: the peer is still joining

    def _wait_round(s):
        """At a boundary with the previous round still open: wait while the peer is alive, at most `grace` seconds."""
        t0 = time.time(); th = s.pending['thread']; beat = t0
        while th.is_alive() and s.peer_alive() and time.time() - t0 < s.grace:
            th.join(0.5)
            if time.time() - beat > 15:                         # a waiting trainer is alive: keep its heartbeat fresh for the peer
                s._hb(s.last_step); beat = time.time()
        if time.time() - t0 > 1:
            s.emit(dict(event='outer18_waited', round=s.round, s=round(time.time() - t0, 1), done=not th.is_alive()))
        return not th.is_alive()

    def _pace(s, step):
        """Keeps the two workers in step. A worker that is ahead of its peer (a peer that joined later, or a slower pod)
        gets the peer's rounds late: without this it would stay ahead for good and merge every update most of an
        interval late. So when the last round landed late AND the peer's heartbeat shows it behind, pause here, at
        the boundary, for about that many steps (at most lag_cap per boundary). A late round with a peer that is not
        behind, or with no fresh heartbeat, is the transport's delay: no pause."""
        late, s.late_steps = s.late_steps, 0
        hb = get_json(f'{s.root}/hb_w{s.peer_w}.json')
        if not (hb and hb.get('nonce') == s.nonce and time.time() - hb.get('time', 0) <= 240) or s.dt <= 0:
            return
        n = min(late, step - int(hb.get('step', step)) - s.lag_margin, s.lag_cap)
        if n <= 0:
            return
        t0 = time.time(); beat = t0
        while time.time() - t0 < n * s.dt and s.peer_alive():
            time.sleep(min(2.0, max(0.05, n * s.dt - (time.time() - t0))))
            if time.time() - beat > 15:
                s._hb(step); beat = time.time()
        s._t_prev = None
        s.emit(dict(event='outer18_paced', step=step, steps=n, s=round(time.time() - t0, 1), late=late, peer_step=hb.get('step')))

    # ------------------------------------------------------------------ one round (background thread)
    def _round(s, r, res, save_step):
        try:
            t0 = time.time()
            s._quantize()
            tq = time.time()
            s._write(r)
            t1 = time.time()
            ok = f'{s.dir}/r{r:06d}_w{s.peer_w}.ok'
            while not os.path.exists(ok):
                if s.cancel.is_set():
                    raise RuntimeError('round cancelled')
                time.sleep(.1)
            t2 = time.time()
            codes = [(s.q, s.sc) if w == s.w else s._read_raw(r, w, t2) for w in range(s.n)]
            t3 = time.time()
            if s.cancel.is_set():
                raise RuntimeError('round cancelled')
            rms = s._update(codes)
            res.update(save_s=0.0, quant_s=round(tq - t0, 1), write_s=round(t1 - tq, 1), peer_wait_s=round(t2 - t1, 1),
                       read_s=round(t3 - t2, 1), update_s=round(time.time() - t3, 1), round_s=round(time.time() - t0, 1), delta_rms=round(rms, 6))
        except Exception as e:
            res['error'] = e

    # ------------------------------------------------------------------ trainer-facing
    def start(s, step, save=None):
        s.cancel.clear()
        OuterSync17.start(s, step, save=False)

    def _finish(s, step):
        res = s.pending['res']
        if 'error' in res:
            s.detach(step, repr(res['error']))
            return
        late = step - s.pending['step'] - s.overlap
        OuterSync17.finish(s, step)                         # the thread is done: applies the first landing part, writes the signature
        s.late_steps = max(0, late)
        if late > 0:
            s.emit(dict(event='outer18_late', round=s.round - 1, steps_late=late))

    def step(s, step):
        """Call once per optimizer step (after the inner update)."""
        s.last_step = step; now = time.time()
        if s._t_prev is not None and (s.dt == 0 or now - s._t_prev < 3 * s.dt):    # seconds per step, without saves, validation and waits
            s.dt = now - s._t_prev if s.dt == 0 else 0.9 * s.dt + 0.1 * (now - s._t_prev)
        s._t_prev = now
        if s.landing:
            s._land()
        if step % 10 == 0:
            s._hb(step)
        if s.detached:
            return
        pd = s.pending
        if pd is not None and step - pd['step'] >= s.overlap and not pd['thread'].is_alive():
            s._finish(step)
        if step % s.every == 0 and not s.detached:
            if s.pending is not None:                           # still open one whole interval later
                if not s._wait_round():
                    s.detach(step, f'round {s.round} incomplete at the next boundary and the peer is not alive')
                    return
                s._finish(step)
                if s.detached:
                    return
            if s.late_steps > s.lag_tol:
                s._pace(step)
            s.start(step)

    def close(s, step):
        """At the last step: land the round in flight if it is complete, start no new one."""
        s.last_step = step
        if s.pending is not None:
            if not s._wait_round():
                s.detach(step, 'round incomplete at the last step')
            else:
                s._finish(step)
        if s.landing:
            s._land(all_=True)

    def release(s):
        s._beat_stop.set()
        s._stop_thread()
        OuterSync17.release(s)
