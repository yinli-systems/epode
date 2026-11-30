#!/usr/bin/env python3
"""CPU metadata/storage/transport-fixture gates; not expert numerical GPU proof."""
import argparse
import ast
import copy
import hashlib
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn
from owner_cache_backend import OwnerCacheShadow, ContractError, assign_owners, install_cached_moe


class ToyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.w13 = nn.Parameter(torch.randn(4, 8, 16)); self.w13.ns_split = 2
        self.w2 = nn.Parameter(torch.randn(4, 16, 4))
        self.router = nn.Parameter(torch.randn(4, 16))
        self.register_buffer("bias", torch.zeros(4))


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = ToyExpert(); self.other = nn.Linear(16, 16, bias=False)
        self.norm = nn.Parameter(torch.ones(16)); self.is_moe = True


class Toy(nn.Module):
    def __init__(self):
        super().__init__(); self.blocks = nn.ModuleList([ToyBlock(), ToyBlock()])


class CpuContractRuntime:
    contract_only = True
    def quantize_into(self, master, bundle):
        # Synthetic CPU fixture, NOT claimed as production quantizer validation.
        if getattr(self, "injected_failure", False):
            raise RuntimeError("injected_owner_quantization_error")
        assert master.device.type == "cpu" and master.is_contiguous()
        w = master.detach().bfloat16()
        for source, (q, s) in ((w, bundle[:2]), (w.transpose(1, 2).contiguous(), bundle[2:])):
            a = source.float(); scale = a.abs().amax(-1).clamp_min(1e-12) / 448.0
            q.copy_((a / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)); s.copy_(scale)
    def accumulate(self, *args):
        raise ContractError("contract_runtime_has_no_numeric_accumulator")


def hook(master):
    def run(sh):
        if sh.grad is not None:
            master.grad.add_(sh.grad.float()); sh.grad = None
    return run


class Broker:
    def __init__(self):
        self.barrier = threading.Barrier(2, timeout=20)
        self.data = {}; self.lock = threading.Lock()
    def exchange(self, index, rank, kind, payload, root=None):
        with self.lock:
            row = self.data.setdefault(index, {})
            row[rank] = (kind, root, payload.clone() if torch.is_tensor(payload) else payload)
        self.barrier.wait()
        row = self.data[index]
        if any((v[0], v[1]) != (kind, root) for v in row.values()):
            raise AssertionError("collective call ordering mismatch")
        if kind == "verify":
            result = row[0][2] == row[1][2]
        elif kind == "status": result = [copy.deepcopy(row[r][2]) for r in range(2)]
        elif kind == "broadcast": result = row[root][2].clone()
        else: result = row[0][2] + row[1][2]
        self.barrier.wait()
        return result


class CpuCollective:
    def __init__(self, broker, rank): self.broker, self.rank, self.call = broker, rank, 0
    def op(self, kind, value, root=None):
        index = self.call; self.call += 1
        return self.broker.exchange(index, self.rank, kind, value, root)
    def verify(self, digest, device):
        if not self.op("verify", digest): raise ContractError("cross_rank_manifest_mismatch")
    def status(self, state, device): return self.op("status", state)
    def broadcast(self, tensor, src): tensor.copy_(self.op("broadcast", tensor, src))
    def reduce(self, tensor, dst):
        value = self.op("reduce", tensor, dst)
        if self.rank == dst: tensor.copy_(value)
    def all_reduce(self, tensor): tensor.copy_(self.op("all_reduce", tensor))


def pair():
    torch.manual_seed(71)
    a = Toy(); models = [a, copy.deepcopy(a)]; broker = Broker(); shadows = []
    for rank, model in enumerate(models):
        sharded = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.endswith("router")]
        shadows.append(OwnerCacheShadow(model, sharded, rank, 2, hook_factory=hook,
                                       runtime=CpuContractRuntime(), collective=CpuCollective(broker, rank)))
    return models, shadows


def together(shadows, fn):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fn, sh) for sh in shadows]
        return [f.result(timeout=25) for f in futures]


def both_eval(sh):
    with torch.no_grad(), sh.on(train=False):
        for e in sh.cache.entries: sh.cache.get(e.master)


def expect(reason, fn):
    try: fn()
    except ContractError as error:
        assert reason in str(error), (reason, str(error))
        return
    raise AssertionError("negative control did not reject: " + reason)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--report", required=True); a = ap.parse_args()
    before = torch.cuda.is_initialized(); assert not before
    rows = []
    def passed(name): rows.append(dict(name=name, passed=True))
    models, ss = pair()
    base = Path("/opt/pretrain_next/code/pair_shard.py")
    node = next(n for n in ast.parse(base.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "assign_owners")
    env = {}; exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(base), "exec"), env)
    ps = [p for n, p in models[0].named_parameters() if p.ndim >= 2 and not n.endswith("router")]
    assert assign_owners(ps, 2) == env["assign_owners"](ps, 2)
    passed("ownership_matches_frozen_pair_shard_algorithm")
    for sh in ss:
        assert all(p.ndim != 3 and shadow.ndim != 3 for _, _, p, shadow in sh.slots)
        expected = sum(p.numel() for _, _, p, _ in sh.slots)
        assert sh.sflat.numel() == expected
        assert sh.sflat.untyped_storage().nbytes() == expected * 2
        assert all(v.untyped_storage().data_ptr() == sh.sflat.untyped_storage().data_ptr() for _, _, _, v in sh.slots)
        assert sh.cache.payload is None
        expect("foreign_masters_not_released", lambda: sh.cache._build_owned(0))
        freed = sh.release_foreign_masters()
        assert freed == sum(p.numel()*4 for p, owner in sh.master_records if owner < 2 and owner != sh.rank)
        for p, owner in sh.master_records:
            if owner < 2 and owner != sh.rank: assert p.untyped_storage().nbytes() == 4
    passed("compact_unique_BF16_storage_and_all_foreign_masters_released")
    together(ss, both_eval)
    assert torch.equal(ss[0].cache.payload, ss[1].cache.payload)
    assert torch.equal(ss[0].cache.scales.view(torch.uint8), ss[1].cache.scales.view(torch.uint8))
    assert all(sh.flat is None and sh.cache.generation == 0 for sh in ss)
    count = [sh.cache.quantized_entries for sh in ss]
    together(ss, both_eval)
    assert count == [sh.cache.quantized_entries for sh in ss]
    passed("synthetic_payload_scale_transport_and_eval_reuse_without_grad_allocation")

    def accumulate(sh):
        with sh.on(train=True):
            for mi in range(2):
                with sh.micro(mi):
                    for e in sh.cache.entries:
                        sh.cache.grad(e.master, sh.cache.binding_epoch).add_((sh.rank+1)*(mi+1))
        sh.reduce_grads()
        return float(sh.grad_norm())
    norms = together(ss, accumulate)
    for sh in ss:
        for e in sh.cache.entries:
            if e.owner == sh.rank: assert torch.equal(e.master.grad, torch.full_like(e.master.grad, 9))
    expected = 9 * math.sqrt(sum(e.elements for e in ss[0].cache.entries))
    assert all(abs(v-expected) / expected < 1e-6 for v in norms)
    passed("two_micro_explicit_grad_binding_full_reduce_and_global_norm_fixture")
    copies = [sh.flat.clone() for sh in ss]
    together(ss, both_eval)
    assert all(torch.equal(sh.flat, cp) for sh, cp in zip(ss, copies))
    together(ss, lambda sh: expect("collective_refresh_preflight_rejected", lambda: sh.on(train=True).__enter__()))
    for sh in ss:
        expect("attach_would_clear_pending_accumulation", sh.attach)
    passed("eval_preserves_accumulated_grads_repeated_train_window_rejected")
    for sh in ss:
        with torch.no_grad():
            for e in sh.cache.entries:
                if e.owner == sh.rank: e.master.data.add_(0.125)
        sh.stepped()
        expect("stale_or_missing_cache", lambda sh=sh: sh.cache.get(sh.cache.entries[0].master))
    together(ss, both_eval)
    assert all(sh.cache.generation == 1 and sh.cache.refreshes == 2 for sh in ss)
    assert all(torch.equal(sh.flat, cp) for sh, cp in zip(ss, copies))
    assert torch.equal(ss[0].cache.payload, ss[1].cache.payload)
    passed("explicit_version_refresh_after_raw_data_update_without_grad_clearing")

    def rebind(sh):
        sh.flat = torch.empty_like(sh.flat)  # A different legitimate full flat allocation.
        with sh.on(train=True):
            assert not bool(sh.flat.any())
            with sh.micro(0):
                p = sh.cache.entries[0].master; epoch = sh.cache.binding_epoch
                original = p.grad
                p.grad = torch.empty_like(original)
                expect("grad_outside_full_flat_buffer", lambda: sh.cache.grad(p, epoch))
                p.grad = None
                expect("missing_fp32_grad_view", lambda: sh.cache.grad(p, epoch))
                p.grad = original
                expect("stale_grad_binding_epoch", lambda: sh.cache.grad(p, epoch-1))
                assert sh.cache.grad(p, epoch) is original
        sh.step_skipped()
        assert sh.version == 1
    together(ss, rebind)
    passed("flat_reallocation_rebind_and_missing_wrong_stale_gradient_negatives")
    together(ss, both_eval)
    assert all(sh.cache.refreshes == 2 for sh in ss)
    for model, sh in zip(models, ss):
        state = sh.owned_state(model)
        assert all("cache" not in name for name in state)
        assert set(model.state_dict()) == set(Toy().state_dict())
        expect("unknown_expert", lambda: sh.cache.get(nn.Parameter(torch.ones(4, 8, 16))))
        p = sh.cache.entries[0].master; old = sh.owner[id(p)]
        sh.owner[id(p)] = 1-old
        expect("expert_ownership_changed", lambda: sh.cache.get(p))
        sh.owner[id(p)] = old
        expect("contract_runtime_cannot_install_production", lambda: install_cached_moe(model, sh))
    passed("unknown_ownership_and_contract_only_backend_negatives_no_cache_checkpoint_keys")

    # Fresh process-equivalent objects load old checkpoint keys, with invalid caches.
    snapshots = [sh.owned_state(m) for m, sh in zip(models, ss)]
    mm, restored = pair()
    for rank, (model, sh) in enumerate(zip(mm, restored)):
        sd = dict(snapshots[0]); sd.update(snapshots[rank])
        missing, extra = model.load_state_dict(sd, strict=False)
        foreign = {n for n, p in model.named_parameters() if not sh.owns(p)}
        assert not extra and not (set(missing)-foreign)
        assert not sh.cache.valid and sh.cache.payload is None
        sh.release_foreign_masters()
    together(restored, both_eval)
    assert torch.equal(restored[0].cache.payload, ss[0].cache.payload)
    assert torch.equal(restored[0].cache.scales.view(torch.uint8), ss[0].cache.scales.view(torch.uint8))
    passed("checkpoint_owned_master_reload_rebuilds_derived_cache")
    # One rank must not return locally while its peer enters a payload collective.
    for attribute, bad_value in (("generation", -9), ("valid", False)):
        saved = getattr(restored[1].cache, attribute)
        setattr(restored[1].cache, attribute, bad_value)
        began = time.monotonic()
        together(restored, lambda sh: expect("collective_refresh_preflight_rejected", lambda: both_eval(sh)))
        assert time.monotonic()-began < 5
        setattr(restored[1].cache, attribute, saved)
    passed("single_rank_stale_generation_and_cache_ready_reject_both_within_5s")
    _, faults = pair()
    for sh in faults: sh.release_foreign_masters()
    faults[0].runtime.injected_failure = True
    began = time.monotonic()
    together(faults, lambda sh: expect("collective_refresh_build_rejected", lambda: both_eval(sh)))
    assert time.monotonic()-began < 5 and all(sh.cache.failed for sh in faults)
    passed("single_rank_python_quant_failure_rejects_both_before_broadcast_within_5s")
    _, mismatched = pair()
    for sh in mismatched: sh.release_foreign_masters()
    master = mismatched[0].cache.entries[0].master
    mismatched[0].owner[id(master)] = 1-mismatched[0].owner[id(master)]
    together(mismatched, lambda sh: expect("collective_refresh_preflight_rejected", lambda: both_eval(sh)))
    passed("single_rank_owner_metadata_error_rejects_both_before_quantization")
    after = torch.cuda.is_initialized(); assert not after
    result = dict(status="PASS", scope="CPU contracts and synthetic transport fixtures only; GPU gates NOT RUN",
                  cuda_initialized_before=before, cuda_initialized_after=after,
                  torch_version=str(torch.__version__), tests=rows,
                  backend_sha256=hashlib.sha256(Path(__file__).with_name("owner_cache_backend.py").read_bytes()).hexdigest())
    Path(a.report).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__": main()
