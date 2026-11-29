"""Isolated owner-generated FP8 expert caches; no CUDA initialization on import.

This is a new explicit backend, not a fake BF16 weight adapter. Raw expert
masters are metadata/autograd targets only in CachedExperts. Only their owner
may read their values, during FP32 -> BF16 -> original two-direction quantization.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch
from torch import nn


class ContractError(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise ContractError(reason)


import os as _os
DEEPOPT_BIDIR = _os.environ.get("DEEPOPT_BIDIR_COLL") == "1"   # deepopt: in-place reduce_scatter / all_gather instead of
DEEPOPT_BIDIR_USED = set()                                         # per-owner reduce / broadcast loops (see _equal_owner_ranges)


def _bidir_note(kind, n):
    if kind not in DEEPOPT_BIDIR_USED:
        DEEPOPT_BIDIR_USED.add(kind)
        print(json.dumps(dict(event="deepopt_bidir_collective", kind=kind, per_rank_elements=n,
                              rank=int(_os.environ.get("RANK", "0")))), flush=True)


def _equal_owner_ranges(ranges, world):
    """[(a0,b0),(a1,b1),...] contiguous from 0 with equal lengths -> per-rank length, else None (then the original
    per-owner reduce / broadcast loop runs). One reduce_scatter / all_gather moves both directions of NVLink at once;
    the original loop runs world one-directional collectives back to back. Values are identical: a two-rank SUM is a single
    IEEE add (order independent), all_gather is a copy."""
    if world < 2 or any(r is None for r in ranges[:world]):
        return None
    n = ranges[0][1] - ranges[0][0]
    if ranges[0][0] != 0 or n <= 0:
        return None
    for r in range(world):
        a, b = ranges[r][0], ranges[r][1]
        if a != r * n or b != (r + 1) * n:
            return None
    return n


def assign_owners(params, world):
    # Exact algorithm from frozen pair_shard.py, independently checked by CPU gate.
    load, owner = [0] * world, {}
    for i in sorted(range(len(params)), key=lambda i: (-params[i].numel(), i)):
        r = min(range(world), key=lambda r: (load[r], r))
        owner[i] = r
        load[r] += params[i].numel()
    return owner, load


class TorchCollective:
    def __init__(self, rank, world):
        self.rank, self.world = rank, world
        self.control_input = self.control_output = None

    def status(self, state, device):
        """Fixed-size, preallocated control exchange, before large allocations.

        Handles recoverable local Python/contract errors. A fatal CUDA/context or
        communicator failure still requires process-group timeout/launcher teardown.
        """
        if self.world == 1:
            return [state]
        import torch.distributed as dist
        require(dist.is_initialized(), "distributed_not_initialized")
        require(dist.get_rank() == self.rank and dist.get_world_size() == self.world,
                "process_group_ownership_mismatch")
        size = 4096
        if self.control_input is None:
            self.control_input = torch.empty(size, dtype=torch.uint8, device=device)
            self.control_output = torch.empty(self.world * size, dtype=torch.uint8, device=device)
        encoded = json.dumps(state, sort_keys=True).encode()
        require(len(encoded) <= size-4, "control_payload_too_large")
        raw = bytearray(size); raw[:4] = len(encoded).to_bytes(4, "little"); raw[4:4+len(encoded)] = encoded
        self.control_input.copy_(torch.frombuffer(raw, dtype=torch.uint8))
        gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        gather(self.control_output, self.control_input)
        received = bytes(self.control_output.cpu().tolist())
        rows = []
        for rank in range(self.world):
            block = received[rank*size:(rank+1)*size]
            count = int.from_bytes(block[:4], "little")
            require(count <= size-4, "invalid_control_payload")
            rows.append(json.loads(block[4:4+count]))
        return rows

    def verify(self, digest, device):
        rows = self.status(dict(phase="manifest", digest=digest), device)
        require(all(row == rows[0] for row in rows), "cross_rank_manifest_mismatch")

    def broadcast(self, tensor, src):
        if self.world > 1:
            import torch.distributed as dist
            dist.broadcast(tensor, src=src)

    def reduce(self, tensor, dst):
        if self.world > 1:
            import torch.distributed as dist
            dist.reduce(tensor, dst=dst, op=dist.ReduceOp.SUM)

    def all_reduce(self, tensor):
        if self.world > 1:
            import torch.distributed as dist
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)


class ProductionRuntime:
    contract_only = False

    def __init__(self, source_manifest=None):
        self.manifest = Path(source_manifest or Path(__file__).with_name("source_contract.json"))
        self.loaded = False

    def load(self):
        if self.loaded:
            return
        require(self.manifest.is_file(), "missing_frozen_source_contract")
        contract = json.loads(self.manifest.read_text())
        for name, meta in contract["sources"].items():
            require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == meta["sha256"],
                    "frozen_source_changed:" + name)
        import moe_fp8
        import deep_gemm
        import fused_bwd_recompute_proto
        modules = {"moe_fp8": moe_fp8, "deep_gemm": deep_gemm,
                   "fused_bwd_recompute_proto": fused_bwd_recompute_proto}
        require(set(contract["module_origins"]) == set(modules), "missing_module_origin_contract")
        for name, module in modules.items():
            expected = contract["module_origins"][name]
            actual = Path(module.__file__).resolve()
            require(actual == Path(expected["path"]).resolve(), "module_origin_mismatch:"+name)
            require(hashlib.sha256(actual.read_bytes()).hexdigest() == expected["sha256"],
                    "imported_module_hash_mismatch:"+name)
        fused_bwd_recompute = fused_bwd_recompute_proto.fused_bwd_recompute
        self.M, self.dg, self.fused = moe_fp8, deep_gemm, fused_bwd_recompute
        self.loaded = True

    @torch.no_grad()
    def quantize_into(self, master, bundle):
        self.load()
        require(master.device.type == "cuda", "production_runtime_requires_cuda")
        require(master.dtype == torch.float32 and master.is_contiguous(),
                "owner_master_must_be_real_contiguous_fp32")
        q, s, qt, st = bundle
        e, o, i = master.shape
        # Preserve the exact original BF16 boundary; no direct FP32 quantization.
        w = master.detach().to(torch.bfloat16).contiguous()
        a, b = self.M.quant_rows(w.reshape(e * o, i))
        q.copy_(a.view_as(q)); s.copy_(b.view_as(s))
        del a, b
        wt = w.transpose(1, 2).contiguous()
        a, b = self.M.quant_rows(wt.reshape(e * i, o))
        qt.copy_(a.view_as(qt)); st.copy_(b.view_as(st))

    def accumulate(self, a, b, grad, offsets):
        self.load()
        self.dg.k_grouped_bf16_gemm_tn_contiguous(
            a.contiguous(), b.contiguous(), grad, None, offsets, grad,
            use_psum_layout=True)


@dataclass(frozen=True)
class Entry:
    name: str
    master: torch.Tensor
    owner: int
    shape: tuple
    q_offset: int
    s_offset: int
    elements: int
    scale_elements: int


class ExpertCacheRegistry:
    def __init__(self, shadow, named_experts, runtime):
        self.shadow, self.runtime = shadow, runtime
        self.entries, self.by_id, self.ranges = [], {}, []
        qoff = soff = 0
        for owner in range(shadow.world):
            qa, sa = qoff, soff
            for name, p in named_experts:
                if shadow.owner[id(p)] != owner:
                    continue
                require(p.ndim == 3 and p.dtype == torch.float32, "bad_expert_master_metadata")
                e, o, i = p.shape
                entry = Entry(name, p, owner, tuple(p.shape), qoff, soff,
                              p.numel(), e * (o + i))
                self.entries.append(entry); self.by_id[id(p)] = entry
                qoff += 2 * p.numel(); soff += entry.scale_elements
            self.ranges.append((qa, qoff, sa, soff))
        require(bool(self.entries), "no_registered_experts")
        self.payload_elements, self.scale_elements = qoff, soff
        self.payload = self.scales = None
        self.bundles = {}
        self.generation = -1
        self.valid = False
        self.verified = False
        self.failed = False
        self.pins = 0
        self.binding_epoch = 0
        self.bound = {}
        self.quantized_entries = 0
        self.refreshes = 0

    def manifest(self):
        return dict(world=self.shadow.world,
                    all_parameters=[(n, tuple(p.shape), self.shadow.owner.get(id(p), self.shadow.world))
                                    for n, p in self.shadow.named_parameters],
                    experts=[(e.name, e.shape, e.owner, e.q_offset, e.s_offset) for e in self.entries],
                    ranges=self.ranges)

    def digest(self):
        return hashlib.sha256(json.dumps(self.manifest(), sort_keys=True).encode()).hexdigest()

    def entry(self, master):
        entry = self.by_id.get(id(master))
        require(entry is not None and entry.master is master, "unknown_expert")
        require(tuple(master.shape) == entry.shape and master.dtype == torch.float32,
                "expert_metadata_changed")
        require(self.shadow.owner.get(id(master)) == entry.owner, "expert_ownership_changed")
        return entry

    def _allocate(self):
        if self.payload is not None:
            return
        dev = self.shadow.device
        self.payload = torch.empty(self.payload_elements, dtype=torch.uint8, device=dev)
        self.scales = torch.empty(self.scale_elements, dtype=torch.float32, device=dev)
        for entry in self.entries:
            e, o, i = entry.shape; n = entry.elements
            q = self.payload[entry.q_offset:entry.q_offset+n].view(torch.float8_e4m3fn).view(e, o, i)
            qt = self.payload[entry.q_offset+n:entry.q_offset+2*n].view(torch.float8_e4m3fn).view(e, i, o)
            s = self.scales[entry.s_offset:entry.s_offset+e*o].view(e, o)
            st = self.scales[entry.s_offset+e*o:entry.s_offset+entry.scale_elements].view(e, i)
            self.bundles[id(entry.master)] = (q, s, qt, st)

    @torch.no_grad()
    def _build_owned(self, generation):
        # Private noncollective build stage. Shadow owns the only refresh protocol.
        require(not self.failed, "registry_failed")
        require(self.pins == 0, "refresh_with_active_backward")
        require(self.shadow.foreign_released, "foreign_masters_not_released")
        require(not self.shadow.micro_active, "refresh_inside_micro")
        require(generation == self.shadow.version, "invalid_build_generation")
        for entry in self.entries:
            self.entry(entry.master)
        self._allocate()
        for entry in self.entries:
            if entry.owner == self.shadow.rank:
                require(entry.master.is_contiguous(), "owner_master_is_placeholder")
                self.runtime.quantize_into(entry.master, self.bundles[id(entry.master)])
                self.quantized_entries += 1

    def _publish(self, generation):
        world, rank = self.shadow.world, self.shadow.rank
        nq = _equal_owner_ranges([(qa, qb) for qa, qb, _, _ in self.ranges], world) if DEEPOPT_BIDIR else None
        ns = _equal_owner_ranges([(sa, sb) for _, _, sa, sb in self.ranges], world) if nq else None
        if nq and ns:
            import torch.distributed as dist
            _bidir_note("expert_payload_all_gather", nq)
            dist.all_gather_into_tensor(self.payload[:world * nq], self.payload[rank * nq:(rank + 1) * nq])
            dist.all_gather_into_tensor(self.scales[:world * ns], self.scales[rank * ns:(rank + 1) * ns])
        else:
          for owner, (qa, qb, sa, sb) in enumerate(self.ranges):
            if qb > qa:
                self.shadow.collective.broadcast(self.payload[qa:qb], owner)
                self.shadow.collective.broadcast(self.scales[sa:sb], owner)
        self.generation = generation
        self.valid = True
        self.refreshes += 1

    def get(self, master):
        entry = self.entry(master)
        require(not self.failed, "registry_failed")
        require(self.valid and self.generation == self.shadow.version, "stale_or_missing_cache")
        require(id(master) in self.bundles, "missing_cache_bundle")
        return entry, self.bundles[id(master)]

    def bind_micro(self):
        require(self.pins == 0, "rebind_with_active_backward")
        self.binding_epoch += 1
        self.bound = {}
        for entry in self.entries:
            p = entry.master
            self.shadow.validate_grad_view(p)
            self.bound[id(p)] = (self.binding_epoch, p.grad)

    def pin(self, p13, p2):
        require(not self.runtime.contract_only, "contract_runtime_cannot_execute_experts")
        require(self.shadow.active and self.shadow.train_active and self.shadow.micro_active,
                "training_requires_explicit_micro_binding")
        for p in (p13, p2):
            self.get(p); self.grad(p, self.binding_epoch)
        self.pins += 1
        return self.generation, self.binding_epoch

    def unpin(self):
        require(self.pins > 0, "unbalanced_backward_pin")
        self.pins -= 1

    def grad(self, master, epoch):
        self.entry(master)
        require(epoch == self.binding_epoch, "stale_grad_binding_epoch")
        require(id(master) in self.bound, "missing_grad_binding")
        self.shadow.validate_grad_view(master)
        bound_epoch, grad = self.bound[id(master)]
        require(bound_epoch == epoch and master.grad is grad, "grad_rebound_during_micro")
        return grad

    def accumulate(self, a, b, master, offsets, generation, epoch):
        require(generation == self.generation == self.shadow.version and self.valid,
                "backward_cache_generation_changed")
        grad = self.grad(master, epoch)
        self.runtime.accumulate(a, b, grad, offsets)


class OwnerCacheShadow:
    """PairShadow semantics with compact nonexpert BF16 storage and explicit caches.

    Public training protocol: on(train=True) -> micro(index) -> fwd/bwd.
    The original full FP32 gradient flat, ownership, reductions and checkpoints stay.
    """
    def __init__(self, model, sharded, rank, world, *, hook_factory, runtime=None, collective=None):
        require(world >= 1 and 0 <= rank < world, "invalid_rank_world")
        self.rank, self.world = rank, world
        owner, self.load = assign_owners(sharded, world)
        self.owner = {id(sharded[i]): r for i, r in owner.items()}
        self.named_parameters = list(model.named_parameters())
        self.device = self.named_parameters[0][1].device
        require(all(p.dtype == torch.float32 for _, p in self.named_parameters), "masters_must_be_fp32")
        require(all(p.device == self.device for _, p in self.named_parameters), "mixed_master_devices")
        self.collective = collective or TorchCollective(rank, world)
        self.runtime = runtime or ProductionRuntime()
        require(self.device.type == "cuda" or self.runtime.contract_only, "CPU_requires_contract_runtime")
        named_experts = [(n, p) for n, p in self.named_parameters if p.ndim == 3]
        require(all(id(p) in self.owner for _, p in named_experts), "expert_missing_owner")
        expert_ids = {id(p) for _, p in named_experts}
        rep = world
        original_slots = [(mod, n, p) for mod in model.blocks.modules()
                          for n, p in list(mod._parameters.items())
                          if p is not None and p.ndim >= 2 and n != "router"]
        require({id(p) for _, _, p in original_slots if p.ndim == 3} == expert_ids,
                "unaccounted_expert_parameter")
        original_slots.sort(key=lambda t: self.owner.get(id(t[2]), rep))
        # Keep master-release records even for experts removed from BF16 refresh.
        self.master_records = [(p, self.owner.get(id(p), rep)) for _, _, p in original_slots]
        slots = [(mod, n, p) for mod, n, p in original_slots if id(p) not in expert_ids]
        self.sflat = torch.empty(sum(p.numel() for _, _, p in slots), dtype=torch.bfloat16, device=self.device)
        self.slots, self.refresh, self.sranges = [], [], [None] * world
        off = 0
        for mod, n, p in slots:
            r = self.owner.get(id(p), rep)
            sh = nn.Parameter(self.sflat[off:off+p.numel()].view_as(p), requires_grad=p.requires_grad)
            if r < world:
                old = self.sranges[r]
                self.sranges[r] = (off if old is None else old[0], off + p.numel())
            if p.requires_grad:
                sh.register_post_accumulate_grad_hook(hook_factory(p))
                self.refresh.append((p, sh, r))
            else:
                with torch.no_grad(): sh.copy_(p)
            self.slots.append((mod, n, p, sh)); off += p.numel()
        self.params = [p for _, p in self.named_parameters if p.requires_grad]
        self.params.sort(key=lambda p: self.owner.get(id(p), rep))
        self.granges, self.param_offsets, off = [], {}, 0
        for r in range(world + 1):
            start = off
            for p in self.params:
                if self.owner.get(id(p), rep) == r:
                    self.param_offsets[id(p)] = off
                    off += p.numel()
            self.granges.append((start, off))
        self.grad_elements = off
        self.flat = None
        self.active = self.train_active = self.micro_active = False
        self.accumulation_pending = False
        self.foreign_released = False
        self.version, self.synced = 0, -1
        self.last_micro = -1
        self.cache = ExpertCacheRegistry(self, named_experts, self.runtime)

    def owns(self, p):
        return self.owner.get(id(p), self.rank) == self.rank

    def release_foreign_masters(self):
        require(not self.active and self.cache.pins == 0, "release_while_active")
        if self.foreign_released:
            return 0
        freed = 0
        for p, owner in self.master_records:
            if owner < self.world and owner != self.rank:
                freed += p.numel() * 4
                p.data = torch.zeros(1, dtype=p.dtype, device=p.device).expand(p.shape)
        self.foreign_released = True
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return freed

    def attach(self):
        require(self.cache.pins == 0 and not self.micro_active, "attach_while_micro_active")
        require(not self.accumulation_pending, "attach_would_clear_pending_accumulation")
        if self.flat is None:
            self.flat = torch.zeros(self.grad_elements, dtype=torch.float32, device=self.device)
        else:
            require(self.flat.numel() == self.grad_elements and self.flat.dtype == torch.float32
                    and self.flat.is_contiguous() and self.flat.device == self.device, "invalid_grad_flat")
            self.flat.zero_()
        for p in self.params:
            off = self.param_offsets[id(p)]
            if p.grad is None or p.grad.data_ptr() != self.flat[off:].data_ptr():
                p.grad = self.flat[off:off+p.numel()].view(p.shape)

    def validate_grad_view(self, p):
        require(self.flat is not None and p.grad is not None, "missing_fp32_grad_view")
        off = self.param_offsets[id(p)]
        g = p.grad
        require(g.dtype == torch.float32 and tuple(g.shape) == tuple(p.shape)
                and g.is_contiguous() and g.device == self.device, "invalid_fp32_grad_view")
        require(g.data_ptr() == self.flat[off:].data_ptr()
                and g.untyped_storage().data_ptr() == self.flat.untyped_storage().data_ptr(),
                "grad_outside_full_flat_buffer")

    @torch.no_grad()
    def sync_working_copies(self, train_request=None):
        # Every rank enters this control exchange, including local cache hits.
        # No rank may return early while its peer is about to publish a cache.
        error = None; digest = None
        try:
            require(not self.active and not self.micro_active and self.cache.pins == 0, "refresh_while_active")
            require(self.foreign_released, "foreign_masters_not_released")
            require(not self.cache.failed, "registry_failed")
            require(not train_request or not self.accumulation_pending, "accumulation_pending_update_or_skip")
            for e in self.cache.entries: self.cache.entry(e.master)
            digest = self.cache.digest()
            if self.synced == self.version:
                require(self.cache.valid and self.cache.generation == self.version, "synced_but_cache_invalid")
        except Exception as exc:
            error = (type(exc).__name__+":"+str(exc))[:240]
        state = dict(phase="refresh_preflight", version=self.version, synced=self.synced,
                     cache_generation=self.cache.generation, cache_valid=self.cache.valid,
                     requested_train=train_request, accumulation_pending=self.accumulation_pending,
                     digest=digest, error=error)
        rows = self.collective.status(state, self.device)
        require(not any(row["error"] for row in rows), "collective_refresh_preflight_rejected:"+str(rows))
        require(all(row == rows[0] for row in rows), "collective_refresh_state_mismatch")
        self.cache.verified = True
        if self.synced == self.version:
            return
        error = None
        try:
            mine = [(p, sh) for p, sh, r in self.refresh if r == self.rank or r >= self.world]
            if mine:
                torch._foreach_copy_([sh for _, sh in mine], [p for p, _ in mine])
            self.cache._build_owned(self.version)
        except Exception as exc:
            error = (type(exc).__name__+":"+str(exc))[:240]
        rows = self.collective.status(dict(phase="refresh_build", version=self.version, error=error), self.device)
        if any(row["error"] for row in rows) or any(row["phase"] != "refresh_build" for row in rows):
            self.cache.failed = True
            raise ContractError("collective_refresh_build_rejected:"+str(rows))
        require(all(row["version"] == self.version for row in rows), "collective_build_version_mismatch")
        nsf = _equal_owner_ranges(self.sranges, self.world) if DEEPOPT_BIDIR else None
        if nsf:
            import torch.distributed as dist
            _bidir_note("bf16_working_copy_all_gather", nsf)
            dist.all_gather_into_tensor(self.sflat[:self.world * nsf], self.sflat[self.rank * nsf:(self.rank + 1) * nsf])
        else:
          for r, bounds in enumerate(self.sranges):
            if bounds is not None:
                self.collective.broadcast(self.sflat[bounds[0]:bounds[1]], r)
        self.cache._publish(self.version)
        self.synced = self.version

    @contextlib.contextmanager
    def on(self, train=False):
        self.sync_working_copies(train_request=bool(train))
        if train:
            self.attach()
            self.accumulation_pending = True
        for mod, n, p, sh in self.slots:
            mod._parameters[n] = sh
        self.active, self.train_active, self.last_micro = True, bool(train), -1
        try:
            yield
            require(not self.micro_active and self.cache.pins == 0, "unfinished_backward_on_context_exit")
        finally:
            for mod, n, p, sh in self.slots:
                mod._parameters[n] = p
            self.active = self.train_active = False

    @contextlib.contextmanager
    def micro(self, index):
        require(self.active and self.train_active and not self.micro_active, "micro_requires_train_context")
        require(type(index) is int and index > self.last_micro, "nonmonotonic_micro_index")
        self.cache.bind_micro()
        self.micro_active, self.last_micro = True, index
        try:
            yield
            require(self.cache.pins == 0, "micro_exited_without_backward")
        finally:
            self.micro_active = False

    def reduce_grads(self):
        require(not self.active and self.cache.pins == 0, "reduce_while_active")
        require(self.flat is not None, "reduce_without_grad_flat")
        ng = _equal_owner_ranges(self.granges, self.world) if DEEPOPT_BIDIR else None
        if ng:
            import torch.distributed as dist
            # owner r receives the SUM of its range (as reduce(dst=r)); the other ranges of this rank's flat are not read
            _bidir_note("fp32_grad_reduce_scatter", ng)
            dist.reduce_scatter_tensor(self.flat[self.rank * ng:(self.rank + 1) * ng], self.flat[:self.world * ng],
                                       op=dist.ReduceOp.SUM)
        else:
          for r in range(self.world):
            a, b = self.granges[r]
            if b > a: self.collective.reduce(self.flat[a:b], r)
        a, b = self.granges[self.world]
        if b > a: self.collective.all_reduce(self.flat[a:b])

    def grad_norm(self):
        a, b = self.granges[self.rank]
        sq = torch.linalg.vector_norm(self.flat[a:b]).square() if b > a else torch.zeros((), device=self.device)
        if self.rank == 0:
            a, b = self.granges[self.world]
            if b > a: sq = sq + torch.linalg.vector_norm(self.flat[a:b]).square()
        self.collective.all_reduce(sq)
        return sq.sqrt()

    def stepped(self):
        require(not self.active and self.cache.pins == 0, "update_while_active")
        require(self.accumulation_pending, "update_without_training_window")
        self.version += 1
        self.cache.valid = False
        self.accumulation_pending = False

    def step_skipped(self):
        require(not self.active and self.cache.pins == 0, "skip_while_active")
        require(self.accumulation_pending, "skip_without_training_window")
        self.accumulation_pending = False

    def owned_state(self, model):
        names = {id(p): n for n, p in model.named_parameters()}
        keep = {id(p) for p in self.params if self.owns(p) and (id(p) in self.owner or self.rank == 0)}
        sd = {}
        for n, t in model.state_dict(keep_vars=True).items():
            if isinstance(t, nn.Parameter) and id(t) in names:
                if id(t) in keep: sd[n] = t.detach()
            elif self.rank == 0:
                sd[n] = t
        return sd


class CachedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wp, p13, p2, src, inv, offsets, tile_e, k, registry, track):
        require(not registry.runtime.contract_only, "contract_runtime_cannot_execute_experts")
        registry.runtime.load()
        M = registry.runtime.M
        e13, c13 = registry.get(p13); e2, c2 = registry.get(p2)
        # epic15a19 generic: was e13 == (44, 2816, 3072), e2 == (44, 3072, 1408), k == 3.
        # Internal consistency instead: e13 == (E, 2F, D), e2 == (E, D, F), x == (N, D), 1 <= k <= E.
        require(len(e13.shape) == 3 and len(e2.shape) == 3 and e13.shape[1] % 2 == 0
                and e2.shape == (e13.shape[0], e13.shape[2], e13.shape[1] // 2)
                and x.ndim == 2 and x.shape[1] == e13.shape[2]
                and type(k) is int and 1 <= k <= e13.shape[0], "unsupported_expert_shape")
        require(x.dtype == wp.dtype == torch.bfloat16, "expert_operands_must_be_bf16")
        require(registry.shadow.active, "expert_call_outside_shadow_context")
        ctx.pinned = False
        if track:
            ctx.generation, ctx.epoch = registry.pin(p13, p2)
            ctx.pinned = True
        try:
            _, xq, sx = M.gather_quant(x, src, keep_bf16=False)
            h = M.gmm_fwd(xq, sx, c13[0], c13[1], tile_e)
            del xq, sx
            yq, sy = M.swiglu_quant(h, wp)
            out = M.gmm_fwd(yq, sy, c2[0], c2[1], tile_e)
            del yq, sy
            y = M.combine_rows(out, inv, x.shape[0], k)
            if track:
                ctx.save_for_backward(x, h, wp, src, inv, offsets, tile_e)
                ctx.registry, ctx.p13, ctx.p2 = registry, p13, p2
                ctx.k, ctx.N = k, x.shape[0]
            return y
        except Exception:
            if ctx.pinned: registry.unpin(); ctx.pinned = False
            registry.failed = True
            raise

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gy):
        r = ctx.registry
        try:
            require(ctx.pinned, "backward_without_pin")
            require(ctx.generation == r.generation == r.shadow.version and r.valid,
                    "backward_cache_generation_changed")
            x, h, wp, src, inv, offsets, tile_e = ctx.saved_tensors
            M = r.runtime.M
            _, c13 = r.get(ctx.p13); _, c2 = r.get(ctx.p2)
            do, doq, sdo = M.gather_quant(gy.contiguous().to(torch.bfloat16), src)
            dy = M.gmm_fwd(doq, sdo, c2[2], c2[3], tile_e)
            del doq, sdo
            y, dh, dhq, sdh, dwp = r.runtime.fused(h, wp, dy)
            del dy
            r.accumulate(do, y, ctx.p2, offsets, ctx.generation, ctx.epoch)
            del do, y
            xp = M.gather_bf16(x, src)
            r.accumulate(dh, xp, ctx.p13, offsets, ctx.generation, ctx.epoch)
            del xp, dh
            dxp = M.gmm_fwd(dhq, sdh, c13[2], c13[3], tile_e)
            del dhq, sdh
            dx = M.combine_rows(dxp, inv, ctx.N, ctx.k)
            return dx, dwp.view_as(wp).to(wp.dtype), None, None, None, None, None, None, None, None, None
        except Exception:
            r.failed = True
            raise
        finally:
            if ctx.pinned: r.unpin(); ctx.pinned = False


@torch.compiler.disable
def cached_experts(x, wp, p13, p2, src, inv, offsets, tile_e, k, registry):
    track = torch.is_grad_enabled() and any(t.requires_grad for t in (x, wp, p13, p2))
    return CachedExperts.apply(x, wp, p13, p2, src, inv, offsets, tile_e, k, registry, track)


def _cached_moe_forward(s, x):
    # Route/aux/shared equations copied from frozen moe_fp8.py::moe_forward.
    r = s._owner_cache_registry
    r.runtime.load(); M = r.runtime.M
    c, shp = s.c, x.shape
    # epic15a19 generic: was (n_exp, top_k, d, exp_ff) == (44, 3, 3072, 1408).
    require(tuple(s.w13.shape) == (c.n_exp, 2 * c.exp_ff, c.d) and tuple(s.w2.shape) == (c.n_exp, c.d, c.exp_ff)
            and type(c.top_k) is int and 1 <= c.top_k <= c.n_exp and shp[-1] == c.d, "unsupported_moe_configuration")
    x = x.reshape(-1, shp[-1]); N, E, k = x.size(0), c.n_exp, c.top_k
    require(N % 128 == 0, "unsupported_non_aligned_token_count")
    with torch.autocast("cuda", enabled=False):
        scores = torch.sigmoid(torch.nn.functional.linear(x.float(), s.router.float()))
    idx = torch.topk(scores + s.bias, k, dim=-1).indices
    w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
    flat = idx.reshape(-1); order = torch.argsort(flat, stable=True)
    counts = torch.histc(flat.float(), bins=E, min=0, max=E-1); ci = counts.to(torch.int64)
    pc = ((ci+M.TILE-1)//M.TILE*M.TILE).clamp(min=M.TILE)
    Mp = N*k+M.TILE*E; pend = pc.cumsum(0); pend[-1:].fill_(Mp); pstart = pend-pc
    e_sorted = flat[order]
    pos = pstart[e_sorted]+torch.arange(N*k, device=x.device)-(ci.cumsum(0)-ci)[e_sorted]
    src = torch.full((Mp,), N, dtype=torch.int64, device=x.device).index_copy_(0, pos, order//k)
    inv = torch.empty_like(pos).scatter_(0, order, pos); offsets = pend.to(torch.int32)
    tile_e = M.tile_experts(offsets, Mp)
    wp = torch.zeros(Mp, device=x.device, dtype=torch.bfloat16).index_copy(
        0, pos, w.reshape(-1)[order].to(torch.bfloat16)).unsqueeze(-1)
    y = cached_experts(x.bfloat16().contiguous(), wp, s.w13, s.w2, src, inv, offsets, tile_e, k, r)
    y = y+s.shared(x.bfloat16()).to(y.dtype)
    f = counts.detach()*(E/(N*k)); P = (scores/scores.sum(-1, keepdim=True)).mean(0)
    aux = c.aux_alpha*(f*P).sum()
    if torch.is_grad_enabled(): s.load.add_(counts.detach())
    return y.view(shp), aux


def install_cached_moe(model, shadow):
    require(isinstance(shadow, OwnerCacheShadow), "wrong_shadow_type")
    require(not shadow.runtime.contract_only, "contract_runtime_cannot_install_production")
    found = set(); layers = 0
    for block in model.blocks:
        if not getattr(block, "is_moe", False): continue
        mod = block.ffn
        a, b = shadow.cache.entry(mod.w13), shadow.cache.entry(mod.w2)
        # epic15a19 generic: was a == (44, 2816, 3072), b == (44, 3072, 1408) and config == (44, 3, 3072, 1408).
        c = mod.c
        require(a.shape == (c.n_exp, 2 * c.exp_ff, c.d) and b.shape == (c.n_exp, c.d, c.exp_ff), "unsupported_expert_shape")
        require(type(c.top_k) is int and 1 <= c.top_k <= c.n_exp and c.exp_ff % 16 == 0 and c.d % 16 == 0,
                "unsupported_moe_configuration")
        require(not hasattr(mod, "_owner_cache_registry"), "backend_already_installed")
        mod._owner_cache_registry = shadow.cache
        mod.forward = MethodType(_cached_moe_forward, mod)
        found.update((id(mod.w13), id(mod.w2))); layers += 1
    require(found == set(shadow.cache.by_id), "unbound_registered_expert")
    return dict(backend="explicit_owner_fp8_cache_v1", layers=layers,
                expert_weights=len(found), raw_weight_fallback=False,
                original_bf16_boundary=True, gpu_validated=False)
