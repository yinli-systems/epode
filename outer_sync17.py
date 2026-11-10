"""DiLoCo outer loop that does not stop training: compressed deltas, wide parallel I/O, fully overlapped round.

Same exchange protocol and outer update as outer_sync.OuterSync (shared directory on object storage, Nesterov outer step
on the mean delta, plain mean for MoE balance biases). Measured on two B300 pods with 2B synthetic parameters, the old
blocking sync stopped training 103-163 s per round (26-38 s write, 27-33 s read, ~25 s CPU update). This version:

  1. int8 deltas, one fp32 scale per 4096 values, with error feedback (this round's quantization error is added to the
     next round's delta, so nothing is lost over time): half the bytes of bf16.
  2. 32 parallel part files (object-storage throughput scales with concurrent objects).
  3. The whole round runs in a background thread: at a sync step start() copies the weights into a pinned snapshot and
     returns; the thread writes this worker's delta, waits for the peers, reads and averages their deltas, applies the
     Nesterov outer step and leaves new_theta - snapshot in a pinned buffer. `overlap` steps later finish() only adds that
     difference to the live weights on the GPU, so the inner steps taken meanwhile are kept:
         p <- p + (theta_new - p_snapshot)  =  theta_new + (inner progress since the snapshot)
     (the "eager / overlapped" DiLoCo variant, Kale et al. 2025: the outer update lands a few inner steps late).
  4. All per-element math runs on the GPU in 1 GiB chunks on a side stream. Every host buffer (theta, momentum, error,
     snapshot, diff, own and peer codes) is allocated once and page-locked in place, every copy is asynchronous, theta and
     momentum are updated in place, and peer parts are read straight into pinned memory: nothing is allocated or cloned
     per round (v3 spent 9 s quantizing and 20 s updating 7B parameters through pageable memory).

Landing (v5): the outer update reaches the live weights in `land` equal parts on consecutive steps (default 8), from a
pinned bf16 copy of theta_new - snapshot. Landing it in one step moved every router's scores at once, faster than the
sign-based balancing biases (3e-3 per step) can follow: in the two-pod 7B smoke the load CV of all layers jumped from
0.09 to 0.4-0.7 and gnorm from 0.34 to 1.0-1.4 right after each round, recovering only 10-25 steps later.

Checkpoints: with save_every (the trainer's checkpoint interval, a multiple of `every`), the round started at a
checkpoint step first writes the outer state it starts from (theta, momentum, error feedback, round) to local disk as raw
fp32 files. A resume from that checkpoint loads the state and re-runs the same round, so the trajectory is the one an
uninterrupted run would take. The last two states are kept.

usage (trainer):  outer = OuterSync17(params, buffers, dir, worker, workers, every, overlap=20, step=step, save_every=N)
                  each optimizer step:  outer.step(step)      at the last step:  outer.close(step)
"""
import glob, hashlib, json, os, shutil, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

PARTS = 32
BLOCK = 4096


def put(path, *bufs):
    with open(path, 'wb') as f:
        for b in bufs:
            f.write(b)
        f.flush(); os.fsync(f.fileno())


def readfull(f, mv):
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            break
        got += k
    return got


BIG = 64 << 20                     # glibc always mmaps allocations above 32 MiB, so these own their pages


def pin(t, reg):
    """Page-lock a CPU tensor. Large ones in place (cudaHostRegister: no copy and no power-of-two rounding, unlike
    pin_memory=True), their pointers recorded in `reg` so release() can unregister them before the memory is freed
    (a freed, still-registered range makes the next allocation at that address fail). Small ones may share heap pages
    with other objects, so they are copied into cudaHostAlloc memory instead."""
    if t.numel() * t.element_size() < BIG:
        return t.pin_memory()
    torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0))
    reg.append(t.data_ptr())
    return t


def raw(t):
    return memoryview(t.numpy()).cast('B')


def q8(x):
    """x (n,) float32 CPU tensor -> (int8 codes (n,), fp32 scales (ceil(n/BLOCK),)), round to nearest."""
    n = x.numel(); pad = (-n) % BLOCK
    xb = torch.nn.functional.pad(x, (0, pad)).view(-1, BLOCK)
    s = xb.abs().amax(1) / 127.0
    s[s == 0] = 1.0
    q = torch.clamp(torch.round(xb / s[:, None]), -127, 127).to(torch.int8)
    return q.view(-1)[:n], s


def dq8(q, s, out=None):
    n = q.numel(); pad = (-n) % BLOCK
    v = (torch.nn.functional.pad(q, (0, pad)).view(-1, BLOCK).float() * s[:, None]).view(-1)[:n]
    if out is None:
        return v
    out.copy_(v); return out


class OuterSync17:
    CH = BLOCK * 65536                                                     # 256M values per GPU chunk, BLOCK-aligned

    def __init__(s, params, buffers, out_dir, worker, workers, every, overlap=20, lr=0.7, mom=0.9, step=0, emit=print,
                 state_dir='', timeout=3600, save_every=0, land=8):
        s.p, s.b, s.dir, s.w, s.n, s.every, s.overlap = list(params), list(buffers), out_dir, worker, workers, every, overlap
        s.lr, s.mom, s.emit, s.timeout, s.save_every, s.land = lr, mom, emit, timeout, save_every, max(1, land)
        if s.overlap + s.land >= every:
            raise ValueError(f'overlap {overlap} + landing {land} steps must be shorter than the outer interval {every}')
        if save_every and save_every % every:
            raise ValueError(f'checkpoint interval {save_every} must be a multiple of the outer interval {every}')
        os.makedirs(out_dir, exist_ok=True)
        s.state_dir = state_dir or os.environ.get('KF_OUTER_STATE', '') or out_dir
        os.makedirs(s.state_dir, exist_ok=True)
        s.np_ = sum(t.numel() for t in s.p); s.total = s.np_ + sum(t.numel() for t in s.b)
        s.dev = s.p[0].device; nb = -(-s.total // BLOCK); s._reg = []
        P = lambda n, dt=torch.float32: pin(torch.empty(n, dtype=dt), s._reg)
        s.snap = P(s.total)                                                 # weights at the round's start
        s.diff = P(s.total) if s.land == 1 else None                       # theta_new - snap, landed at once ...
        s.diff16 = P(s.total, torch.bfloat16) if s.land > 1 else None       # ... or in s.land equal parts from bf16
        s.landing = 0
        s.q, s.sc = P(s.total, torch.int8), P(nb)                          # this worker's codes
        s.peer = {w: (P(s.total, torch.int8), P(nb)) for w in range(s.n) if w != s.w}
        s.pending = None; s.sigs = {}
        s.stream = torch.cuda.Stream(device=s.dev)
        sd = s.state_path(step) if step else ''
        if sd and os.path.exists(f'{sd}/meta.json'):
            s._load_state(sd)
            emit(dict(event='outer17_resume', step=step, round=s.round))
            if step % every == 0:
                s.start(step, save=False)          # the saved state is the one this checkpoint's round started from: re-run it
        else:
            if step:
                emit(dict(event='outer_fresh_start', step=step))
            s.theta = s.flat_cpu(torch.empty(s.total)); s.m = torch.zeros(s.np_); s.err = torch.zeros(s.total); s.round = 0
            s.share_start()
            s.theta, s.m, s.err = pin(s.theta, s._reg), pin(s.m, s._reg), pin(s.err, s._reg)

    def release(s):
        """Unregister the page-locked buffers (before they are freed). The trainer's instance lives as long as the process."""
        if s.pending is not None:
            s.pending['thread'].join()
        for ptr in getattr(s, '_reg', []):
            torch.cuda.cudart().cudaHostUnregister(ptr)
        s._reg = []

    def __del__(s):
        try:
            s.release()
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def state_path(s, step):
        return f'{s.state_dir}/state17_w{s.w}_s{step:08d}'

    def sig(s):
        return hashlib.sha256(s.theta[::997].numpy().tobytes()).hexdigest()[:16]

    def _save_state(s, step):
        d = s.state_path(step); tmp = d + '.tmp'
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(lambda kv: put(f'{tmp}/{kv[0]}.f32', raw(kv[1])), [('theta', s.theta), ('m', s.m), ('err', s.err)]))
        put(f'{tmp}/meta.json', json.dumps(dict(round=s.round, step=step, total=s.total, np=s.np_, sig=s.sig())).encode())
        shutil.rmtree(d, ignore_errors=True); os.replace(tmp, d)
        for old in sorted(glob.glob(f'{s.state_dir}/state17_w{s.w}_s' + '[0-9]' * 8))[:-2]:      # 86 GB each at 7B
            shutil.rmtree(old, ignore_errors=True)

    def _load_state(s, d):
        meta = json.load(open(f'{d}/meta.json'))
        if meta['total'] != s.total or meta['np'] != s.np_:
            raise RuntimeError(f'outer state {d} is for {meta["total"]} values, the model has {s.total}')
        ld = lambda k, n: pin(torch.from_numpy(np.fromfile(f'{d}/{k}.f32', dtype=np.float32, count=n)), s._reg)
        s.theta, s.m, s.err, s.round = ld('theta', s.total), ld('m', s.np_), ld('err', s.total), meta['round']
        if s.theta.numel() != s.total or s.m.numel() != s.np_ or s.err.numel() != s.total or s.sig() != meta['sig']:
            raise RuntimeError(f'outer state {d} is incomplete or corrupt')

    def flat_cpu(s, out):
        o = 0
        for t in s.p + s.b:
            out[o:o + t.numel()].copy_(t.detach().reshape(-1), non_blocking=True); o += t.numel()
        torch.cuda.synchronize()
        return out

    def add_to_live(s, flat, scale=1.0):
        """live += scale * flat, chunk per tensor from pinned memory (H2D at full PCIe rate)."""
        o = 0
        for t in s.p + s.b:
            n = t.numel()
            t.data.add_(flat[o:o + n].view_as(t).to(device=t.device, non_blocking=True).to(t.dtype), alpha=scale); o += n
        torch.cuda.synchronize()

    def _land(s, all_=False):
        """Apply the next 1/land of the pending outer update (or all that is left)."""
        k = s.landing if all_ else 1
        s.add_to_live(s.diff16, scale=k / s.land); s.landing -= k

    def load_into(s, flat):
        o = 0
        for t in s.p + s.b:
            t.data.copy_(flat[o:o + t.numel()].view_as(t).to(device=t.device, dtype=t.dtype), non_blocking=True); o += t.numel()
        torch.cuda.synchronize()

    def path(s, r, w, k):
        return f'{s.dir}/r{r:06d}_w{w}.p{k:02d}.bin'

    def share_start(s):
        """Worker 0's weights become everyone's start (random init differs across machines)."""
        path, mark = f'{s.dir}/start17.f32', f'{s.dir}/start17.sha'
        if os.environ.get('KF_START_SHA_ONLY'):    # every worker resumed the same checkpoint: compare hashes, ship no weights
            mine = hashlib.sha256(memoryview(s.theta.numpy()).cast('B')).hexdigest()   # no 27.7 GB bytes copy (pod N: 188 GB cap)
            if s.w == 0:
                put(mark + '.tmp', mine.encode()); os.replace(mark + '.tmp', mark); return
            t0 = time.time()
            while not os.path.exists(mark):
                if time.time() - t0 > s.timeout:
                    raise TimeoutError('DiLoCo start hash did not arrive')
                time.sleep(1)
            got = ''
            for _ in range(120):                   # object storage: the name can appear before its bytes
                got = open(mark).read().strip()
                if len(got) == 64:
                    break
                time.sleep(1)
            if got != mine:
                raise RuntimeError(f'DiLoCo start weights differ between workers (different checkpoints?) {got[:16]} {mine[:16]}')
            s.emit(dict(event='outer17_start_hash_match', sha=mine[:16]))
            return
        if s.w == 0:
            arr = s.theta.numpy(); put(path, arr.tobytes()); put(mark, hashlib.sha256(arr.tobytes()).hexdigest().encode())
            return
        t0 = time.time()
        while not (os.path.exists(mark) and os.path.exists(path) and os.path.getsize(path) == s.total * 4):
            if time.time() - t0 > s.timeout:
                raise TimeoutError('DiLoCo start weights did not arrive')
            time.sleep(1)
        for _ in range(60):                    # eventually consistent storage: full size can appear before the bytes
            arr = np.fromfile(path, dtype=np.float32)
            if hashlib.sha256(arr.tobytes()).hexdigest() == open(mark).read().strip():
                break
            time.sleep(5)
        else:
            raise RuntimeError('DiLoCo start weights failed their hash check')
        s.theta = torch.from_numpy(arr.copy()); s.load_into(s.theta)

    # ------------------------------------------------------------------ one round's exchange (background thread)
    def _chunks(s):
        nb = -(-s.total // BLOCK)
        return [(c[0], c[-1] + 1) for c in np.array_split(np.arange(nb), PARTS)]

    def _write(s, r):
        qn, scn, ch = s.q.numpy(), s.sc.numpy(), s._chunks()
        def one(k):
            b0, b1 = ch[k]
            put(s.path(r, s.w, k), memoryview(scn[b0:b1]).cast('B'), memoryview(qn[b0 * BLOCK:min(b1 * BLOCK, s.total)]).cast('B'))
        with ThreadPoolExecutor(PARTS) as pool:
            list(pool.map(one, range(PARTS)))
        put(f'{s.dir}/r{r:06d}_w{s.w}.ok', str(s.total).encode())

    def _read_raw(s, r, w, t0):
        """Peer w's int8 codes and scales for round r, read straight into this worker's pinned buffers for that peer."""
        q, sc = s.peer[w]; qn, scn, ch = q.numpy(), sc.numpy(), s._chunks()
        def one(k):
            b0, b1 = ch[k]; e = min(b1 * BLOCK, s.total); size = (b1 - b0) * 4 + e - b0 * BLOCK; path = s.path(r, w, k)
            while not (os.path.exists(path) and os.path.getsize(path) == size):
                if time.time() - t0 > s.timeout:
                    raise TimeoutError('DiLoCo part did not arrive: ' + path)
                time.sleep(.05)
            with open(path, 'rb') as f:
                got = readfull(f, memoryview(scn[b0:b1]).cast('B')) + readfull(f, memoryview(qn[b0 * BLOCK:e]).cast('B'))
            if got != size:
                raise IOError(f'short read {path}: {got} of {size} bytes')
        with ThreadPoolExecutor(PARTS) as pool:
            list(pool.map(one, range(PARTS)))
        return q, sc

    def _quantize(s):
        """x = theta - snap + err  ->  int8 codes s.q, fp32 block scales s.sc, and err <- x - dequant(q)."""
        n = s.total
        with torch.cuda.stream(s.stream):
            for i in range(0, n, s.CH):
                j = min(n, i + s.CH); b0 = i // BLOCK
                x = s.theta[i:j].to(s.dev, non_blocking=True) - s.snap[i:j].to(s.dev, non_blocking=True) + s.err[i:j].to(s.dev, non_blocking=True)
                xb = torch.nn.functional.pad(x, (0, (-x.numel()) % BLOCK)).view(-1, BLOCK)
                bs = xb.abs().amax(1).div_(127.0)
                bs.masked_fill_(bs == 0, 1.0)
                qb = torch.clamp(torch.round(xb / bs[:, None]), -127, 127)
                s.err[i:j].copy_((xb - qb * bs[:, None]).view(-1)[:j - i], non_blocking=True)
                s.q[i:j].copy_(qb.to(torch.int8).view(-1)[:j - i], non_blocking=True)
                s.sc[b0:b0 + bs.numel()].copy_(bs, non_blocking=True)
        s.stream.synchronize()

    def _update(s, codes):
        """avg = mean of dequantized deltas; Nesterov outer step; theta, m updated in place; diff <- new - snap."""
        n, nw = s.total, len(codes)
        with torch.cuda.stream(s.stream):
            sq = torch.zeros((), device=s.dev, dtype=torch.float64)
            for i in range(0, n, s.CH):
                j = min(n, i + s.CH); b0 = i // BLOCK; nb = -(-(j - i) // BLOCK); pad = (-(j - i)) % BLOCK
                avg = None
                for q, sc in codes:
                    qg = torch.nn.functional.pad(q[i:j].to(s.dev, non_blocking=True), (0, pad)).view(-1, BLOCK).float()
                    v = (qg * sc[b0:b0 + nb].to(s.dev, non_blocking=True)[:, None]).view(-1)[:j - i]
                    avg = v if avg is None else avg.add_(v)
                avg.div_(nw)
                nv = s.theta[i:j].to(s.dev, non_blocking=True)
                pe = max(i, min(j, s.np_))                                 # [i, pe) are parameters, [pe, j) balancing biases
                if pe > i:
                    a = avg[:pe - i]
                    m = s.m[i:pe].to(s.dev, non_blocking=True).mul_(s.mom).add_(a)
                    nv[:pe - i].sub_(s.lr * (a + s.mom * m))
                    s.m[i:pe].copy_(m, non_blocking=True); sq += a.square().sum(dtype=torch.float64)
                if j > pe:
                    nv[pe - i:].sub_(avg[pe - i:])
                s.theta[i:j].copy_(nv, non_blocking=True)
                nv.sub_(s.snap[i:j].to(s.dev, non_blocking=True))
                if s.diff16 is not None:
                    s.diff16[i:j].copy_(nv.to(torch.bfloat16), non_blocking=True)
                else:
                    s.diff[i:j].copy_(nv, non_blocking=True)
            rms = (sq / max(1, s.np_)).sqrt()
        s.stream.synchronize()
        return float(rms)

    def _round(s, r, res, save_step):
        try:
            t0 = time.time()
            if save_step:
                s._save_state(save_step)
            ts = time.time()
            s._quantize()
            tq = time.time()
            s._write(r)
            t1 = time.time()
            while not all(os.path.exists(f'{s.dir}/r{r:06d}_w{w}.ok') for w in range(s.n)):
                if time.time() - t1 > s.timeout:
                    raise TimeoutError(f'DiLoCo peer did not arrive for round {r}')
                time.sleep(.1)
            t2 = time.time()
            codes = [(s.q, s.sc) if w == s.w else s._read_raw(r, w, t2) for w in range(s.n)]
            t3 = time.time()
            rms = s._update(codes)
            res.update(save_s=round(ts - t0, 1), quant_s=round(tq - ts, 1), write_s=round(t1 - tq, 1), peer_wait_s=round(t2 - t1, 1),
                       read_s=round(t3 - t2, 1), update_s=round(time.time() - t3, 1), round_s=round(time.time() - t0, 1), delta_rms=round(rms, 6))
        except Exception as e:                                             # surfaced in finish()
            res['error'] = e

    # ------------------------------------------------------------------ trainer-facing
    def start(s, step, save=None):
        if s.landing:                                                      # never snapshot a half-landed update
            s._land(all_=True)
        if save is None:
            save = bool(s.save_every) and step % s.save_every == 0
        t0 = time.time(); r = s.round
        s.flat_cpu(s.snap)
        res = {}
        th = threading.Thread(target=s._round, args=(r, res, step if save else 0), daemon=True); th.start()
        s.pending = dict(round=r, step=step, thread=th, res=res, copy_s=round(time.time() - t0, 2))

    def finish(s, step):
        pd = s.pending; r = pd['round']; t0 = time.time()
        pd['thread'].join()
        res = pd['res']
        if 'error' in res:
            raise res['error']
        t1 = time.time()
        if s.diff16 is None:
            s.add_to_live(s.diff)                                          # p <- p + (theta_new - snapshot)
        else:
            s.landing = s.land; s._land()                                  # first of s.land equal parts, the rest in step()
        s.round = r + 1; s.pending = None
        for f in glob.glob(f'{s.dir}/r{r - 2:06d}_w{s.w}*'):
            os.remove(f)
        sig = s.sig(); s.sigs[r] = sig                                       # every worker must reach the same theta each round;
        keep = dict(sorted(s.sigs.items())[-50:]); s.sigs = keep            # the checkpoint keeper compares these files
        put(f'{s.dir}/sig_w{s.w}.json.tmp', json.dumps({str(k): v for k, v in keep.items()}).encode())
        os.replace(f'{s.dir}/sig_w{s.w}.json.tmp', f'{s.dir}/sig_w{s.w}.json')
        s.emit(dict(event='outer17', round=r, start_step=pd['step'], step=step, theta_sig=sig, copy_s=pd['copy_s'],
                    join_wait_s=round(t1 - t0, 2), apply_s=round(time.time() - t1, 2),
                    **{k: res[k] for k in ('save_s', 'quant_s', 'write_s', 'peer_wait_s', 'read_s', 'update_s', 'round_s', 'delta_rms')}))

    def step(s, step):
        """Call once per optimizer step (after the inner update)."""
        if s.landing:
            s._land()
        if s.pending is not None and step - s.pending['step'] >= s.overlap:
            s.finish(step)
        if step % s.every == 0 and s.pending is None:
            s.start(step)

    def close(s, step):
        """At the last step: land the round in flight, start no new one."""
        if s.pending is not None:
            s.finish(step)
        if s.landing:
            s._land(all_=True)
