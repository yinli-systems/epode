"""Make train_dense1b.py: train_text13.py + single-node data parallel (torchrun). Same math per rank; Shadow's flat fp32
grad buffer is averaged once per optimizer step (the kf7b DDP path), so every rank applies the identical update."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)
rep("    a = ap.parse_args()\n",
    "    a = ap.parse_args()\n"
    "    import torch.distributed as dist\n"
    "    WS, RANK = int(os.environ.get('WORLD_SIZE', '1')), int(os.environ.get('RANK', '0'))\n"
    "    if WS > 1:\n"
    "        torch.cuda.set_device(int(os.environ['LOCAL_RANK'])); dist.init_process_group('nccl')\n")
rep("    if not a.share_gpu and clients():", "    if not a.share_gpu and RANK == 0 and clients():")
rep("a.seed + 100003 * a.worker_id)", "a.seed + 100003 * (a.worker_id + RANK))")
rep("reels.load_state(sd['reels'])", "reels.load_state(sd['reels'][RANK] if isinstance(sd['reels'], list) else sd['reels'])")
rep("    log = open(f'{a.out}/log.jsonl', 'a')\n", "    log = open(f'{a.out}/log.jsonl', 'a') if RANK == 0 else None\n")
rep("    def emit(d):\n", "    def emit(d):\n        if RANK:\n            return\n")
rep("VAL = int(os.environ.get('KF_VAL_EVERY', '0') or 0)", "VAL = int(os.environ.get('KF_VAL_EVERY', '0') or 0) if RANK == 0 else 0")
rep("        if tm:\n            torch.cuda.synchronize(); tp['shadow_total']",
    "        if WS > 1:                              # mean gradient over ranks (one flat fp32 buffer) and mean loss\n"
    "            shadow.all_reduce(); dist.all_reduce(total, op=dist.ReduceOp.AVG)\n"
    "        if tm:\n            torch.cuda.synchronize(); tp['shadow_total']")
rep("step += 1; seen += a.accum * a.micro * c.seq", "step += 1; seen += a.accum * a.micro * c.seq * WS")
rep("        if not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps) or attach):\n",
    "        if WS > 1 and step % 250 == 0:         # identical updates keep ranks equal; re-sync anyway against any drift\n"
    "            with torch.no_grad():\n"
    "                for p in model.parameters():\n"
    "                    dist.broadcast(p.data, 0)\n"
    "        SAVE = not a.no_save and (step % a.save_every == 0 or step == (a.stop_step or a.steps) or attach)\n"
    "        if SAVE and WS > 1:\n"
    "            RS = [None] * WS; dist.all_gather_object(RS, reels.state())\n"
    "        elif SAVE:\n"
    "            RS = reels.state()\n"
    "        if SAVE and RANK == 0:\n")
rep("reels=reels.state(), step=step", "reels=RS, step=step")
rep("    emit(dict(event='done', step=step))\n",
    "    emit(dict(event='done', step=step))\n"
    "    if WS > 1:\n"
    "        dist.barrier(); dist.destroy_process_group()\n")
open(dst, 'w').write(s)
print('patched', dst)
