#!/usr/bin/env python3
"""Two-pod DiLoCo sync benchmark: old OuterSync (bf16, 8 parts, blocking) vs OuterSync17 (int8 + error feedback,
32 parts, overlapped), on synthetic parameters of the size given, through the real /workspace exchange directory.
Run the same command on both pods with --worker 0 (pod B) and --worker 1 (pod A). Both must print identical theta_sig
values per round. Reports, per round: time training is blocked (old: whole sync; new: snapshot + finish) and the
background time hidden behind training.
With --skip-old only the new path runs; --save-round K writes the checkpoint state at round K (to --state-dir, local
disk); during each overlap a bf16 matmul loop stands in for training and its TFLOP/s is compared with an idle baseline,
which shows how much the background round slows the trainer.
usage: sync_test17.py --worker W --params 2e9 --dir /workspace/.../sync17_test [--rounds 3] [--overlap-s 60]
                      [--skip-old] [--save-round 2 --state-dir /opt/...]
"""
import argparse, json, os, shutil, time
import torch
import outer_sync
import outer_sync17


def make_params(n, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    per = 256 * 2**20
    return [torch.randn(min(per, n - i), device='cuda', generator=g) * .02 for i in range(0, n, per)]


def perturb(ps, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    for p in ps:
        p.add_(torch.randn(p.shape, device='cuda', generator=g) * 1e-3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--worker', type=int, required=True); ap.add_argument('--params', type=float, default=2e9)
    ap.add_argument('--dir', required=True); ap.add_argument('--rounds', type=int, default=3); ap.add_argument('--overlap-s', type=float, default=60)
    ap.add_argument('--skip-old', action='store_true'); ap.add_argument('--save-round', type=int, default=0); ap.add_argument('--state-dir', default='')
    a = ap.parse_args(); n = int(a.params); W = a.worker
    out = []
    emit = lambda d: (out.append(d), print(json.dumps(d), flush=True))
    if not a.skip_old:                                                # ---- old: blocking bf16 exchange
        ps = make_params(n, 1234)
        old = outer_sync.OuterSync(ps, [], f'{a.dir}/old', W, 2, every=1, emit=emit, timeout=1800)
        for r in range(1, a.rounds + 1):
            perturb(ps, 100 * r + W)
            t0 = time.time(); old.sync(r); emit(dict(kind='old', round=r, blocked_s=round(time.time() - t0, 1)))
        del old, ps; torch.cuda.empty_cache()
    A_ = torch.randn(8192, 8192, device='cuda', dtype=torch.bfloat16); B_ = torch.randn(8192, 8192, device='cuda', dtype=torch.bfloat16)
    def busy(seconds):                                                # stand-in for training on the default stream
        torch.cuda.synchronize(); t0 = time.time(); k = 0
        while time.time() - t0 < seconds:
            for _ in range(20):
                A_ @ B_
            torch.cuda.synchronize(); k += 20
        return round(k * 2 * 8192 ** 3 / (time.time() - t0) / 1e12, 1)
    emit(dict(kind='baseline', tflops=busy(15)))
    # ---- new: int8 + 32 parts, overlapped with (simulated) training
    ps = make_params(n, 1234)
    new = outer_sync17.OuterSync17(ps, [], f'{a.dir}/new', W, 2, every=1, overlap=1, emit=emit, timeout=1800, state_dir=a.state_dir)
    for r in range(1, a.rounds + 1):
        perturb(ps, 100 * r + W)
        t0 = time.time(); new.start(r, save=(r == a.save_round)); t_start = time.time() - t0
        tflops = busy(a.overlap_s)                                    # training continues here
        perturb(ps, 100 * r + 50 + W)                                 # inner progress during the overlap
        t1 = time.time(); new.finish(r); t_fin = time.time() - t1
        emit(dict(kind='new', round=r, blocked_s=round(t_start + t_fin, 1), start_s=round(t_start, 1), finish_s=round(t_fin, 1), tflops_during_round=tflops))
    new.release()
    print('SYNC_TEST_DONE', flush=True)


if __name__ == '__main__':
    main()
