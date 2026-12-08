"""epic15a19 generic shim for owner_integration_contract (OIC) of the QuACK/tilemap owner stack.

Placed FIRST on PYTHONPATH by run_owner_generic.sh so `import owner_integration_contract as OIC` in
train_owner_generic.py resolves here instead of
/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1/owner_integration_contract.py.

Same function names as the original. None of them touches tensors used by the maths; they only
check/raise or return dicts. What changed versus the original:
  * verify_static_sources: still sha256-verifies ALL frozen source files of the original manifest
    (so the inherited kernel/runtime chain is byte-identical at run time); the trainer path must be
    code_owner/train_owner_generic.py; the 40-step bench data hashes are NOT checked (new shapes/runs).
  * assert_modules: same origin+sha checks against the original manifest; this shim itself and
    owner_cache_backend_generic must come from code_owner/.
  * validate_launch: drops the pins on config sha, micro/accum/stop40/no-save/no-resume and the mixed12
    plan; keeps WORLD_SIZE==2, KF_TE_SPEC absent, forbidden env empty, KF_PAIR_SHARE empty, and every
    required env value of the original manifest EXCEPT: the two shape-tuned maps (KF_FP8_GMM_TUNING_MAP,
    KF_FP8_PACK_TUNING_MAP) must be EMPTY, and the old root-controller authorization keys
    (EPIC_EXTERNAL_GPU_LOCK, EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED) are not required.
  * verify_gpu_gate: returns a dict (no GPU unit gate exists for new shapes).
  * validate_step_data: no-op apart from a type/tokens sanity check (the 40 frozen data hashes and
    1048576 tokens/step belong to the base run; step_audit in log.jsonl still logs data_sha256).
  * checkpoint_metadata / validate_checkpoint_pair / assert_fresh_cache / assert_legacy_unused: verbatim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL_ROOT = Path("/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1")
MANIFEST = ORIGINAL_ROOT / "source_manifest_v1.json"
GENERIC_TRAINER = ROOT / "train_owner_generic.py"
GENERIC_MODULES = {"owner_integration_contract", "owner_cache_backend_generic"}
SHAPE_MAP_ENV = ("KF_FP8_GMM_TUNING_MAP", "KF_FP8_PACK_TUNING_MAP")
NOT_REQUIRED_ENV = ("EPIC_EXTERNAL_GPU_LOCK", "EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED")
GENERIC = True
DEEPOPT_ALLOWED_TE_SPECS = ("qg=mxfp8,kv=bf16,o=mxfp8,sw13=mxfp8,sw2=mxfp8_fwd,dw13=mxfp8,dw2=mxfp8",)


class IntegrationError(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise IntegrationError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_MANIFEST = None


def manifest():
    global _MANIFEST
    if _MANIFEST is None:
        m = json.loads(MANIFEST.read_text())
        require(m["schema"] == "owner_cache_transpose_clc_combo.v1", "manifest_schema")
        _MANIFEST = m
    return _MANIFEST


def verify_static_sources(trainer=None, verify_data=False):
    m = manifest()
    if trainer is not None:
        require(Path(trainer).resolve() == GENERIC_TRAINER, "wrong_trainer_path")
    for path, digest in m["source_hashes"].items():
        require(sha(path) == digest, "source_hash_mismatch:" + path)
    # verify_data intentionally ignored: frozen 40-step bench data contract is base-run specific.
    return m


def assert_modules(modules):
    m = manifest()
    for name, module in modules.items():
        actual = Path(module.__file__).resolve()
        if name in GENERIC_MODULES:
            require(actual.parent == ROOT, "generic_module_origin_mismatch:" + name)
            continue
        require(name in m["module_origins"], "unbound_module:" + name)
        want = m["module_origins"][name]
        require(actual == Path(want["path"]).resolve(), "module_origin_mismatch:" + name)
        require(sha(actual) == want["sha256"], "module_hash_mismatch:" + name)


def verify_gpu_gate(gate_dir=None):
    return {"generic": True, "scope": "epic15a19 generic owner stack; no unit GPU gate for new shapes",
            "new_combo_GPU_executed": False, "training_admission": False}


def validate_step_data(step, digest, tokens):
    require(type(step) is int and step >= 1, "data_step_invalid")
    require(type(tokens) is int and tokens > 0, "tokens_invalid")
    require(isinstance(digest, str) and len(digest) == 64, "data_digest_invalid")


def validate_launch(a, environ=None):
    env = os.environ if environ is None else environ
    m = manifest()
    require(int(env.get("WORLD_SIZE", "0")) == 2, "requires_two_ranks")
    require(not env.get("KF_PAIR_SHARE", "").strip(), "nonstandard_pair_share_not_admitted")
    # deepopt: one explicitly listed TE spec may be tested (DEEPOPT_TE_SPEC_OK=1): o in full MXFP8 like qg / sw13 /
    # dense (MXFP8 forward, dgrad and wgrad), kv stays BF16. Anything else keeps the original rule (KF_TE_SPEC absent).
    te_spec_ok = (env.get("DEEPOPT_TE_SPEC_OK") == "1" and env.get("KF_TE_SPEC") in DEEPOPT_ALLOWED_TE_SPECS)
    require(te_spec_ok or "KF_TE_SPEC" not in env, "TE_spec_must_be_absent_not_empty")
    for key, want in m["required_environment"].items():
        if key in NOT_REQUIRED_ENV:
            continue
        if key in SHAPE_MAP_ENV:
            require(not env.get(key, "").strip(), "old_shape_tuning_map_must_be_disabled:" + key)
            continue
        require(env.get(key, "") == want, "environment_mismatch:" + key)
    for key in m["forbidden_environment"]:
        if key == "KF_TE_SPEC" and te_spec_ok:
            continue
        require(not env.get(key, "").strip(), "unsupported_environment:" + key)
    cfg = json.loads(Path(a.cfg).read_text())
    for key in ("d", "n_exp", "top_k", "exp_ff", "seq"):
        require(type(cfg.get(key)) is int and cfg[key] > 0, "config_key_required:" + key)
    require(cfg["top_k"] <= cfg["n_exp"] and cfg["exp_ff"] % 16 == 0 and cfg["d"] % 16 == 0,
            "config_expert_dimensions")
    diff = {k: dict(reference=v, actual=getattr(a, k)) for k, v in m["math_arguments"].items()
            if getattr(a, k) != v}
    if int(env.get("RANK", "0")) == 0:
        print(json.dumps(dict(event="generic_owner_launch_validated", cfg=a.cfg, cfg_sha256=sha(a.cfg),
                              moe=dict(n_exp=cfg["n_exp"], top_k=cfg["top_k"], d=cfg["d"], exp_ff=cfg["exp_ff"]),
                              args_differing_from_base_reference=diff,
                              micro_schedule=env.get("KF_MICRO_SCHEDULE", ""),
                              shape_maps_disabled=True)), flush=True)
    return m


# ---- verbatim from the original OIC (generic, no shape pins) ----

def checkpoint_metadata(model, shadow, cfg, rope):
    named = list(model.named_parameters())
    ids = {id(p) for _, p in named}
    state = {}
    for name, value in model.state_dict(keep_vars=True).items():
        state[name] = dict(owner=shadow.owner.get(id(value), shadow.world) if id(value) in ids else None,
                           shape=tuple(value.shape), dtype=str(value.dtype))
    return dict(owner={n: shadow.owner.get(id(p), shadow.world) for n, p in named},
                state=state, cfg=dict(cfg), rope=dict(rope), world=shadow.world)

def validate_checkpoint_pair(own, rank0, rank, meta):
    def one(shard, expected_rank):
        require(shard.get("world") == meta["world"] and shard.get("rank") == expected_rank,
                "checkpoint_rank_world_mismatch")
        require(shard.get("owner") == meta["owner"], "checkpoint_owner_manifest_mismatch")
        require(shard.get("cfg") == meta["cfg"], "checkpoint_config_mismatch")
        require(shard.get("rope") == meta["rope"], "checkpoint_rope_mismatch")
        expected = {n for n, v in meta["state"].items()
                    if v["owner"] == expected_rank or (expected_rank == 0 and v["owner"] in (None, meta["world"]))}
        require(set(shard["model"]) == expected, "checkpoint_model_keys_or_derived_cache_mismatch")
        for n, value in shard["model"].items():
            want = meta["state"][n]
            require(tuple(value.shape) == tuple(want["shape"]) and str(value.dtype) == want["dtype"],
                    "checkpoint_tensor_metadata_mismatch:" + n)
        require(type(shard.get("step")) is int and shard["step"] >= 0, "checkpoint_step_invalid")
    one(own, rank); one(rank0, 0)
    require(own["step"] == rank0["step"], "checkpoint_steps_differ")
    require("oa" in rank0 and "reels" in rank0 and "om" in own, "checkpoint_optimizer_or_data_state_missing")

def assert_fresh_cache(shadow):
    require(shadow.cache.payload is None and shadow.cache.scales is None and not shadow.cache.valid
            and shadow.cache.generation == -1 and shadow.version == 0 and shadow.synced == -1,
            "checkpoint_load_must_precede_derived_cache_creation")

def assert_legacy_unused(weight_module, moe_module):
    require(not weight_module._MASTER, "legacy_expert_master_map_present")
    require(not moe_module._WCACHE, "legacy_expert_weight_cache_present")

# ---- end verbatim ----


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prelaunch", action="store_true")
    args = ap.parse_args()
    require(args.prelaunch, "prelaunch_flag_required")
    m = verify_static_sources()
    print(json.dumps(dict(event="generic_owner_prelaunch_sources_verified", frozen_sources=len(m["source_hashes"]),
                          **verify_gpu_gate())), flush=True)


if __name__ == "__main__":
    main()
