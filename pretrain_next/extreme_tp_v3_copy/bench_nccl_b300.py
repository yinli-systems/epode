#!/usr/bin/env python3
"""2xB300 NVLink5 Collective Benchmark: `reduce_scatter_tensor` (59.7 GB FP32) + `all_gather_into_tensor` (26.9 GB uint8)
plus Overlap Test with Concurrent GEMM Compute!
"""
import json
import os
import time
import torch
import torch.distributed as dist


def main():
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = f'cuda:{rank}'

    # Exact Shape-C sizes from dp120_c3_C1:
    # owned_elems per rank = 7,458,521,088 FP32 -> 29.834 GB per rank (59.668 GB total flat!)
    # expert payload per rank = 13,421,772,800 uint8 -> 13.422 GB per rank (26.844 GB total!)
    ng = 7_458_521_088
    nq = 13_421_772_800
    flat = torch.ones(world * ng, dtype=torch.float32, device=dev)
    payload = torch.ones(world * nq, dtype=torch.uint8, device=dev)

    # Warmup
    for _ in range(4):
        dist.reduce_scatter_tensor(flat[rank * ng:(rank + 1) * ng], flat, op=dist.ReduceOp.SUM)
        dist.all_gather_into_tensor(payload, payload[rank * nq:(rank + 1) * nq])
    torch.cuda.synchronize()

    rep = 10
    rs_times, ag_times = [], []
    for _ in range(rep):
        s0 = torch.cuda.Event(enable_timing=True); e0 = torch.cuda.Event(enable_timing=True)
        s1 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        dist.barrier()
        s0.record()
        dist.reduce_scatter_tensor(flat[rank * ng:(rank + 1) * ng], flat, op=dist.ReduceOp.SUM)
        e0.record()
        s1.record()
        dist.all_gather_into_tensor(payload, payload[rank * nq:(rank + 1) * nq])
        e1.record()
        torch.cuda.synchronize()
        rs_times.append(s0.elapsed_time(e0))
        ag_times.append(s1.elapsed_time(e1))

    # Also test 4-bucket overlapped reduce_scatter during simulated ~250ms backward GEMMs!
    a_mat = torch.randn(16384, 3072, dtype=torch.bfloat16, device=dev)
    b_mat = torch.randn(3072, 16384, dtype=torch.bfloat16, device=dev)
    comm_stream = torch.cuda.Stream(device=dev, priority=-1)

    for _ in range(3):
        _ = torch.mm(a_mat, b_mat)
    torch.cuda.synchronize()

    # Measure sequential GEMMs + RS vs overlapped 4-bucket RS + GEMMs
    n_gemms = 32  # ~4 buckets of 8 GEMMs (~220 ms compute)
    seq_times, ovl_times, gemm_only_times = [], [], []
    for _ in range(6):
        dist.barrier()
        t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _g in range(n_gemms):
            c_out = torch.mm(a_mat, b_mat)
        t1.record()
        torch.cuda.synchronize()
        gemm_only_times.append(t0.elapsed_time(t1))

        dist.barrier()
        s_seq = torch.cuda.Event(enable_timing=True); e_seq = torch.cuda.Event(enable_timing=True)
        s_seq.record()
        for _g in range(n_gemms):
            c_out = torch.mm(a_mat, b_mat)
        dist.reduce_scatter_tensor(flat[rank * ng:(rank + 1) * ng], flat, op=dist.ReduceOp.SUM)
        e_seq.record()
        torch.cuda.synchronize()
        seq_times.append(s_seq.elapsed_time(e_seq))

        dist.barrier()
        s_ovl = torch.cuda.Event(enable_timing=True); e_ovl = torch.cuda.Event(enable_timing=True)
        nb = 4
        chunk = ng // nb
        s_ovl.record()
        for b_idx in range(nb):
            for _g in range(n_gemms // nb):
                c_out = torch.mm(a_mat, b_mat)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev)
                # Reduce Rank 0's b_idx slice and Rank 1's b_idx slice simultaneously!
                r0_sl = flat[b_idx * chunk:(b_idx + 1) * chunk]
                r1_sl = flat[ng + b_idx * chunk:ng + (b_idx + 1) * chunk]
                dist.reduce(r0_sl, dst=0, op=dist.ReduceOp.SUM, async_op=True)
                dist.reduce(r1_sl, dst=1, op=dist.ReduceOp.SUM, async_op=True)
        torch.cuda.current_stream().wait_stream(comm_stream)
        e_ovl.record()
        torch.cuda.synchronize()
        ovl_times.append(s_ovl.elapsed_time(e_ovl))

    rs_med = round(sorted(rs_times)[rep // 2], 2)
    ag_med = round(sorted(ag_times)[rep // 2], 2)
    if rank == 0:
        print(json.dumps({
            'env': {k: os.environ.get(k) for k in ('NCCL_PROTO', 'NCCL_ALGO', 'NCCL_NVLS_ENABLE', 'NCCL_MIN_NCHANNELS', 'NCCL_MAX_NCHANNELS', 'NCCL_BUFFSIZE')},
            'reduce_scatter_29_8GB_ms': rs_med,
            'rs_algbw_GBs': round((ng * 4 / 1e9) / (rs_med / 1e3), 1),
            'all_gather_13_4GB_ms': ag_med,
            'ag_algbw_GBs': round((nq / 1e9) / (ag_med / 1e3), 1),
            'gemm_only_ms': round(sorted(gemm_only_times)[3], 2),
            'seq_gemm_plus_rs_ms': round(sorted(seq_times)[3], 2),
            'overlapped_4bucket_ms': round(sorted(ovl_times)[3], 2),
            'net_hidden_rs_ms': round(sorted(seq_times)[3] - sorted(ovl_times)[3], 2),
        }))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
