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
  CPU math uses torch (multi-threaded) on pinned buffers; nothing is cloned per round.

usage (trainer):  outer = OuterSync17(params, buffers, dir, worker, workers, every, overlap=20)
                  each optimizer step:  outer.step(step)
"""
import glob, hashlib, os, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

PARTS = 32
BLOCK = 4096


def put(path, data):
    with open(path, 'wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())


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
    def __init__(s, params, buffers, out_dir, worker, workers, every, overlap=20, lr=0.7, mom=0.9, step=0, emit=print,
                 state_dir='', timeout=3600):
        s.p, s.b, s.dir, s.w, s.n, s.every, s.overlap = list(params), list(buffers), out_dir, worker, workers, every, overlap
        s.lr, s.mom, s.emit, s.timeout = lr, mom, emit, timeout
        os.makedirs(out_dir, exist_ok=True)
        s.state_dir = state_dir or os.environ.get('KF_OUTER_STATE', '') or out_dir
        os.makedirs(s.state_dir, exist_ok=True)
        s.np_ = sum(t.numel() for t in s.p); s.total = s.np_ + sum(t.numel() for t in s.b)
        s.snap = torch.empty(s.total, dtype=torch.float32, pin_memory=True)     # weights at the round's start
        s.diff = torch.empty(s.total, dtype=torch.float32, pin_memory=True)     # theta_new - snap, filled by the thread
        s.pending = None; s.saver = None
        path = s.state_path(step) if step else ''
        if path and os.path.exists(path):
            st = torch.load(path, map_location='cpu')
            s.theta, s.m, s.err, s.round = st['theta'], st['m'], st['err'], st['round']
        else:
            if step:
                emit(dict(event='outer_fresh_start', step=step))
            s.theta = s.flat_cpu(torch.empty(s.total)); s.m = torch.zeros(s.np_); s.err = torch.zeros(s.total); s.round = 0
            s.share_start()

    # ------------------------------------------------------------------ helpers
    def state_path(s, step):
        return f'{s.state_dir}/state17_w{s.w}_s{step:08d}.pt'

    def flat_cpu(s, out):
        o = 0
        for t in s.p + s.b:
            out[o:o + t.numel()].copy_(t.detach().reshape(-1), non_blocking=True); o += t.numel()
        torch.cuda.synchronize()
        return out

    def add_to_live(s, flat):
        """live += flat, chunk per tensor from pinned memory (H2D at full PCIe rate)."""
        o = 0
        for t in s.p + s.b:
            n = t.numel()
            t.data.add_(flat[o:o + n].view_as(t).to(device=t.device, non_blocking=True).to(t.dtype)); o += n
        torch.cuda.synchronize()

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

    def _write(s, r, x):
        q, sc = q8(x)
        qn, scn = q.numpy(), sc.numpy()
        def one(k):
            b0, b1 = s._chunks()[k]
            put(s.path(r, s.w, k), scn[b0:b1].tobytes() + qn[b0 * BLOCK:min(b1 * BLOCK, s.total)].tobytes())
        with ThreadPoolExecutor(PARTS) as pool:
            list(pool.map(one, range(PARTS)))
        put(f'{s.dir}/r{r:06d}_w{s.w}.ok', str(s.total).encode())
        return q, sc

    def _read(s, r, w, t0):
        ch = s._chunks()
        def one(k):
            b0, b1 = ch[k]; nq = min(b1 * BLOCK, s.total) - b0 * BLOCK; size = (b1 - b0) * 4 + nq; path = s.path(r, w, k)
            while not (os.path.exists(path) and os.path.getsize(path) == size):
                if time.time() - t0 > s.timeout:
                    raise TimeoutError('DiLoCo part did not arrive: ' + path)
                time.sleep(.05)
            raw = np.fromfile(path, dtype=np.uint8)
            return torch.from_numpy(raw[:(b1 - b0) * 4].view(np.float32).copy()), torch.from_numpy(raw[(b1 - b0) * 4:].view(np.int8).copy())
        with ThreadPoolExecutor(PARTS) as pool:
            parts = list(pool.map(one, range(PARTS)))
        return dq8(torch.cat([p[1] for p in parts]), torch.cat([p[0] for p in parts]))

    def _round(s, r, res):
        try:
            t0 = time.time()
            x = s.theta - s.snap + s.err                                   # this worker's delta + carried error
            q, sc = s._write(r, x)
            mine = dq8(q, sc)
            s.err = x - mine                                               # error feedback for the next round
            t1 = time.time()
            while not all(os.path.exists(f'{s.dir}/r{r:06d}_w{w}.ok') for w in range(s.n)):
                if time.time() - t1 > s.timeout:
                    raise TimeoutError(f'DiLoCo peer did not arrive for round {r}')
                time.sleep(.1)
            t2 = time.time()
            avg = mine.clone()
            for w in range(s.n):
                if w != s.w:
                    avg += s._read(r, w, t2)
            avg /= s.n
            t3 = time.time()
            s.m.mul_(s.mom).add_(avg[:s.np_])
            new = s.theta.clone()
            new[:s.np_] -= s.lr * (avg[:s.np_] + s.mom * s.m)
            new[s.np_:] -= avg[s.np_:]
            torch.sub(new, s.snap, out=s.diff)
            res.update(new=new, write_s=round(t1 - t0, 1), peer_wait_s=round(t2 - t1, 1), read_s=round(t3 - t2, 1),
                       update_s=round(time.time() - t3, 1), delta_rms=round(float(avg[:s.np_].pow(2).mean().sqrt()), 6))
        except Exception as e:                                             # surfaced in finish()
            res['error'] = e

    # ------------------------------------------------------------------ trainer-facing
    def start(s, step):
        t0 = time.time(); r = s.round
        s.flat_cpu(s.snap)
        res = {}
        th = threading.Thread(target=s._round, args=(r, res), daemon=True); th.start()
        s.pending = dict(round=r, step=step, thread=th, res=res, copy_s=round(time.time() - t0, 2))

    def finish(s, step):
        pd = s.pending; r = pd['round']; t0 = time.time()
        pd['thread'].join()
        res = pd['res']
        if 'error' in res:
            raise res['error']
        t1 = time.time()
        s.add_to_live(s.diff)                                              # p <- p + (theta_new - snapshot)
        s.theta = res['new']; s.round = r + 1; s.pending = None
        for f in glob.glob(f'{s.dir}/r{r - 2:06d}_w{s.w}*'):
            os.remove(f)
        sig = hashlib.sha256(s.theta[::997].numpy().tobytes()).hexdigest()[:16]
        s.emit(dict(event='outer17', round=r, start_step=pd['step'], step=step, theta_sig=sig, copy_s=pd['copy_s'],
                    join_wait_s=round(t1 - t0, 2), apply_s=round(time.time() - t1, 2),
                    **{k: res[k] for k in ('write_s', 'peer_wait_s', 'read_s', 'update_s', 'delta_rms')}))

    def step(s, step):
        """Call once per optimizer step (after the inner update)."""
        if s.pending is not None and step - s.pending['step'] >= s.overlap:
            s.finish(step)
        if step % s.every == 0 and s.pending is None:
            s.start(step)

    def save(s, step):
        if s.saver:
            s.saver.join()
        state, path = dict(theta=s.theta, m=s.m.clone(), err=s.err.clone(), round=s.round), s.state_path(step)
        def work():
            torch.save(state, path + '.tmp'); os.replace(path + '.tmp', path)
            for old in sorted(glob.glob(f'{s.state_dir}/state17_w{s.w}_s*.pt'))[:-2]:
                os.remove(old)
        s.saver = threading.Thread(target=work, daemon=True); s.saver.start()
