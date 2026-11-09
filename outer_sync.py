"""DiLoCo outer loop: workers train alone, then exchange parameter deltas through a directory both pods can see.

Every --outer-every steps each worker writes delta = theta_global - theta_local (bf16, split into PARTS files) and waits for its
peers' files. theta_global <- Nesterov step on the mean delta; MoE balance biases take the plain mean. Inner optimizer states stay local.

The exchange directory is object storage: a file can take 0-50 s to appear on the other pod, and a marker can appear before the data.
Writers fsync in place, because rename copies the object, and readers poll each part for its full size.
Outer state stays on local disk, saved in the background at steps that line up with trainer checkpoints, so a resume finds matching
state. Round 0 hands worker 0's weights to everyone: identical updates on different starting points would never bring workers together.
"""
import glob, hashlib, os, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

PARTS = 8


def put(path, data):
    with open(path, 'wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())


class OuterSync:
    def __init__(s, params, buffers, out_dir, worker, workers, every, lr=0.7, mom=0.9, step=0, emit=print, state_dir='', timeout=1800):
        s.p, s.b, s.dir, s.w, s.n, s.every, s.lr, s.mom, s.emit, s.timeout = list(params), list(buffers), out_dir, worker, workers, every, lr, mom, emit, timeout
        os.makedirs(out_dir, exist_ok=True)
        state_dir = state_dir or os.environ.get('KF_OUTER_STATE', '') or out_dir
        os.makedirs(state_dir, exist_ok=True)
        s.np_ = sum(t.numel() for t in s.p); s.state_dir = state_dir; s.saver = None
        s.save_every = int(os.environ.get('KF_OUTER_SAVE', '500'))
        if step and os.path.exists(s.state_path(step)):
            st = torch.load(s.state_path(step), map_location='cpu'); s.theta, s.m, s.round = st['theta'], st['m'], st['round']
        else:
            # no outer state for this step (a new phase starting off a sync boundary, e.g. decay at step 19200 in a fresh
            # exchange dir): start a new outer loop from worker 0's current weights, as at step 0
            if step:
                emit(dict(event='outer_fresh_start', step=step))
            s.theta, s.m, s.round = s.flat(), torch.zeros(s.np_), 0
            s.share_start()

    def state_path(s, step):
        return f'{s.state_dir}/state_w{s.w}_s{step:08d}.pt'

    def save(s, step):
        if s.saver:
            s.saver.join()
        state, path = dict(theta=s.theta, m=s.m, round=s.round), s.state_path(step)   # sync() rebinds these tensors, never mutates them

        def work():
            torch.save(state, path + '.tmp'); os.replace(path + '.tmp', path)
            for old in sorted(glob.glob(f'{s.state_dir}/state_w{s.w}_s*.pt'))[:-2]:
                os.remove(old)
        s.saver = threading.Thread(target=work, daemon=True); s.saver.start()

    def flat(s):
        return torch.cat([t.detach().float().flatten().cpu() for t in s.p + s.b])

    def share_start(s):
        """Worker 0's weights become everyone's start; random init differs across machines, so a shared seed is not enough."""
        path, mark = f'{s.dir}/start.f32', f'{s.dir}/start.sha'
        if s.w == 0:
            put(path, s.theta.numpy().tobytes())
            put(mark, hashlib.sha256(s.theta.numpy().tobytes()).hexdigest().encode())
            return
        s.wait([mark]); t0 = time.time(); size = s.theta.numel() * 4
        while not (os.path.exists(path) and os.path.getsize(path) == size):
            if time.time() - t0 > s.timeout:
                raise TimeoutError('DiLoCo start weights did not arrive')
            time.sleep(1)
        for attempt in range(30):         # /workspace is eventually consistent: full size can appear before the bytes do
            start = np.fromfile(path, dtype=np.float32)
            if hashlib.sha256(start.tobytes()).hexdigest() == open(mark).read().strip():
                break
            time.sleep(10)
        else:
            raise RuntimeError('DiLoCo start weights failed their hash check')
        s.theta = torch.from_numpy(start); s.load(s.theta)

    def load(s, flat):
        o = 0
        for t in s.p + s.b:
            t.data.copy_(flat[o:o + t.numel()].view_as(t).to(device=t.device, dtype=t.dtype)); o += t.numel()

    def wait(s, paths):
        t0 = time.time()
        while not all(os.path.exists(p) for p in paths):
            if time.time() - t0 > s.timeout:
                raise TimeoutError('DiLoCo peer did not arrive: ' + str([p for p in paths if not os.path.exists(p)][:2]))
            time.sleep(.1)
        return paths

    def path(s, r, w, k):
        return f'{s.dir}/r{r:06d}_w{w}.p{k}.bin'

    def write(s, delta, r):
        x = delta.bfloat16().view(torch.int16).numpy()
        with ThreadPoolExecutor(PARTS) as pool:
            list(pool.map(lambda kc: put(s.path(r, s.w, kc[0]), kc[1].tobytes()), enumerate(np.array_split(x, PARTS))))
        put(f'{s.dir}/r{r:06d}_w{s.w}.ok', str(delta.numel()).encode())

    def read(s, r, w, total):
        t0 = time.time()

        def part(job):
            k, size = job; path = s.path(r, w, k)
            while not (os.path.exists(path) and os.path.getsize(path) == size * 2):
                if time.time() - t0 > s.timeout:
                    raise TimeoutError('DiLoCo part did not arrive: ' + path)
                time.sleep(.1)
            return np.fromfile(path, dtype=np.int16)
        sizes = [len(c) for c in np.array_split(np.empty(total, dtype=np.bool_), PARTS)]
        with ThreadPoolExecutor(PARTS) as pool:
            return torch.from_numpy(np.concatenate(list(pool.map(part, enumerate(sizes))))).view(torch.bfloat16).float()

    def sync(s, step):
        t0 = time.time(); r = s.round; local = s.flat(); delta = s.theta - local
        s.write(delta, r)
        t1 = time.time()
        s.wait([f'{s.dir}/r{r:06d}_w{w}.ok' for w in range(s.n)])
        waited = time.time() - t1
        t2 = time.time()
        mine = delta.bfloat16().float()                         # the same rounded values peers read, so every worker computes identical numbers
        avg = sum(mine if w == s.w else s.read(r, w, delta.numel()) for w in range(s.n)) / s.n
        t3 = time.time()
        s.m = s.mom * s.m + avg[:s.np_]
        new = s.theta.clone(); new[:s.np_] -= s.lr * (avg[:s.np_] + s.mom * s.m); new[s.np_:] -= avg[s.np_:]
        s.theta = new; s.load(new)
        s.round = r + 1
        if step % s.save_every == 0:
            s.save(step)
        for f in glob.glob(f'{s.dir}/r{r - 2:06d}_w{s.w}*'):      # own files only: two workers removing one file crashes the slower one
            os.remove(f)
        sig = hashlib.sha256(new[::997].numpy().tobytes()).hexdigest()[:16]    # both workers must print the same value for a round
        s.emit(dict(event='outer', round=r, step=step, theta_sig=sig, write_s=round(t1 - t0, 1), wait_s=round(waited, 1), read_s=round(t3 - t2, 1), total_s=round(time.time() - t0, 1),
                    delta_rms=round(float(avg[:s.np_].pow(2).mean().sqrt()), 6)))
