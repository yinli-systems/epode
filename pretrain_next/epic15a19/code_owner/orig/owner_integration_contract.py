
import quack_owner_contract as _QOC
QUACK_OWNER_PROOF = _QOC.verify()
import tilemap_owner_contract as _TMOC
TILEMAP_OWNER_PROOF = _TMOC.verify()
"""CPU-only launch, provenance, and checkpoint contracts for one frozen candidate."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "source_manifest_v1.json"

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

def manifest():
    m = json.loads(MANIFEST.read_text())
    require(m["schema"] == "owner_cache_transpose_clc_combo.v1", "manifest_schema")
    return m

def verify_static_sources(trainer=None, verify_data=False):
    m = manifest()
    if trainer is not None:
        require(Path(trainer).resolve() == Path(m["trainer"]).resolve(), "wrong_trainer_path")
    for path, digest in m["source_hashes"].items():
        require(sha(path) == digest, "source_hash_mismatch:" + path)
    if verify_data:
        for path, digest in m["data_hashes"].items():
            require(sha(path) == digest, "data_hash_mismatch:" + path)
    return m

def assert_modules(modules):
    m = manifest()
    for name, module in modules.items():
        require(name in m["module_origins"], "unbound_module:" + name)
        want = m["module_origins"][name]
        actual = Path(module.__file__).resolve()
        require(actual == Path(want["path"]).resolve(), "module_origin_mismatch:" + name)
        require(sha(actual) == want["sha256"], "module_hash_mismatch:" + name)

GATE_NAMES = {
    "configured_maps_software_and_sources_verified",
    "owner_map_and_unique_compact_storage",
    "two_rank_original_quant_payload_and_scales_exact",
    "cross_rank_ownership_manifest_negative",
    "eval_after_accumulation_no_grad_clear_and_repeat_window_negative",
    "one_real_normuon17_adam_update_and_optimizer_states_exact",
    "adam_all_state_and_groups_exact",
    "post_update_eval_refresh_before_train",
    "unknown_missing_bundle_wrong_owner_and_placeholder_negatives",
    "fresh_registry_checkpoint_reload_and_cache_rebuild",
    "restored_adam_all_state_and_groups_exact",
    "restored_multi_micro_grad_rebinding_and_skip_generation",
    "single_rank_generation_coordinated_rejection",
    "single_rank_valid_coordinated_rejection",
    "single_rank_python_quant_failure_coordinated_rejection",
}

def validate_gpu_reports(reports, m):
    require(len(reports) == 2, "requires_two_rank_reports")
    verifier_path = m["gate_verifier"]
    require(sha(verifier_path) == m["source_hashes"][verifier_path], "gpu_verifier_hash_mismatch")
    spec = importlib.util.spec_from_file_location("_frozen_owner_gate_verifier", verifier_path)
    verifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
    expected = dict(backend_sha256=m["backend_sha256"], source_contract_sha256=m["backend_source_contract_sha256"], gate_sha256=m["gate_sha256"])
    expected.update(m["unit_launch_provenance"])
    require(verifier.expected_hashes() == expected, "v4_actual_expected_provenance_mismatch")
    accepted = verifier.verify(reports, expected)
    for rank, r in enumerate(reports):
        require(r.get("schema") == "owner_cache_gpu_gate.v4", "gpu_gate_schema")
        require(r.get("status") == "PASS" and r.get("rank") == rank, "gpu_gate_not_passed_for_rank")
        require(r.get("GPU_full_shape_included") is True, "gpu_gate_full_shape_required")
        require(r.get("backend_sha256") == m["backend_sha256"], "gpu_gate_backend_mismatch")
        require(r.get("source_contract_sha256") == m["backend_source_contract_sha256"], "gpu_gate_contract_mismatch")
        tests = r.get("tests", [])
        require(tests and all(t.get("passed") is True and t.get("rank") == rank for t in tests), "gpu_gate_test_failed")
        require(GATE_NAMES <= {t.get("test") for t in tests}, "gpu_gate_missing_required_tests")
        micros = [t for t in tests if t.get("test") == "layer_fwd_bwd_micro_exact"]
        require(any(t.get("N") == 32768 and t.get("label") == "generation0" for t in micros),
                "gpu_gate_actual_full_micro_missing")
        require(sum(t.get("label") == "restored" for t in micros) >= 2, "gpu_gate_restored_multimicro_missing")
    return accepted

def verify_unit_gate(gate_dir=None):
    m = manifest()
    raw = gate_dir or os.environ.get("EPIC_OWNER_GATE_DIR") or m["expected_gate_directory"]
    require(bool(raw), "EPIC_OWNER_GATE_DIR_required_after_unit_gate")
    d = Path(raw)
    require(d.resolve() == Path(m["expected_gate_directory"]).resolve(), "gpu_gate_directory_not_bound")
    require(d.is_absolute() and d.is_dir(), "gpu_gate_directory_missing")
    combined = d / "combined_acceptance.json"
    require(combined.is_file(), "combined_acceptance_missing")
    paths = [d / ("report.rank%d.json" % rank) for rank in (0, 1)]
    require(all(p.is_file() for p in paths), "gpu_gate_reports_missing")
    reports = [json.loads(p.read_text()) for p in paths]
    expected = validate_gpu_reports(reports, m)
    require(json.loads(combined.read_text()) == expected, "combined_acceptance_mismatch")
    return dict(directory=str(d), combined_sha256=sha(combined), reports={str(p): sha(p) for p in paths})

def verify_original_gpu_gate(gate_dir=None):
    m = manifest()
    unit = verify_unit_gate()
    target = Path(gate_dir or m["larger_gate_directory"])
    require(target.resolve() == Path(m["larger_gate_directory"]).resolve(), "larger_gate_directory_not_bound")
    import upstream_admission as upstream
    require(Path(upstream.__file__).resolve() == Path(m["larger_admission"]).resolve(), "larger_admission_origin")
    require(sha(upstream.__file__) == m["source_hashes"][m["larger_admission"]], "larger_admission_hash")
    path = m["larger_verifier"]
    require(sha(path) == m["source_hashes"][path], "larger_verifier_hash")
    spec = importlib.util.spec_from_file_location("_frozen_owner_larger_shape_verifier", path)
    verifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
    combined = target / "large_shape.acceptance.json"
    require(target.is_dir() and combined.is_file(), "actual_larger_shape_acceptance_required")
    require(all((target / ("large_shape.report.rank%d.json" % r)).is_file() for r in (0,1)),
            "actual_larger_shape_both_rank_reports_required")
    actual = verifier.verify_actual(target)
    require(json.loads(combined.read_text()) == actual, "larger_shape_combined_mismatch")
    return dict(unit_gate=unit, larger_gate=dict(directory=str(target), acceptance_sha256=sha(combined),
                rank_reports=actual["rank_report_hashes"], full40_admission_sha256=actual["full40_admission_sha256"]),
                scope="v4 + admitted fresh micro8 full40 + larger-N layer gate; no mixed full-model result yet")

def _verify_inherited_gpu_gate(gate_dir=None):
    base = verify_original_gpu_gate(gate_dir)
    import tuned_map_admission as tuned
    assert_modules({"tuned_map_admission": tuned})
    import head_combo_admission as head
    assert_modules({"head_combo_admission": head})
    return dict(original_unit_and_larger_gate=base, tuned_map_gate=tuned.verify_tuning(manifest()),
                head_gate=head.verify_head(manifest()),
                scope="New head32768 plus tuned-pack bundle; original trainer math; no prior individual result is promoted; fresh40 only")

_DATA_EXPECTED = None
def validate_step_data(step, digest, tokens):
    global _DATA_EXPECTED
    if _DATA_EXPECTED is None:
        m = manifest()
        p = m["bench_data_contract"]
        require(sha(p) == m["source_hashes"][p], "bench_reader_contract_hash")
        d = json.loads(Path(p).read_text())
        require(d.get("passed") is True and d.get("mix") == "real=1" and d.get("updates") == 40,
                "bench_reader_contract_scope")
        _DATA_EXPECTED = tuple(d["per_step_int64_rows_sha256"])
    require(type(step) is int and 1 <= step <= 40, "data_step_outside_fresh40")
    require(tokens == 1048576, "wrong_global_training_tokens")
    require(digest == _DATA_EXPECTED[step-1], "actual_step_data_hash_mismatch")


def validate_launch(a, environ=None):
    env = os.environ if environ is None else environ
    m = manifest()
    require(int(env.get("WORLD_SIZE", "0")) == 2, "requires_two_ranks")
    for key, want in m["math_arguments"].items():
        require(getattr(a, key) == want, "math_argument_mismatch:" + key)
    require(sha(a.cfg) == m["config_sha256"], "model_config_mismatch")
    plan = env.get("EPIC_MICRO_PLAN", "")
    require(plan in m["allowed_micro_schedules"], "named_mixed_plan_required")
    expected = m["allowed_micro_schedules"][plan]
    require(env.get("KF_MICRO_SCHEDULE", "") == ",".join(map(str, expected)), "mixed_schedule_not_exactly_admitted")
    require(sum(expected) == 256 and [sum(expected[r::2]) for r in (0,1)] == [128,128],
            "mixed_schedule_global_or_rank_rows")
    require(len(expected) // 2 == {"mixed10":13,"mixed12":11}[plan], "mixed_schedule_local_count")
    require(not env.get("KF_PAIR_SHARE", "").strip(), "nonstandard_pair_share_not_admitted")
    require("KF_TE_SPEC" not in env, "TE_spec_must_be_absent_not_empty")
    for key, want in m["required_environment"].items():
        require(env.get(key, "") == want, "environment_mismatch:" + key)
    for key in m["forbidden_environment"]:
        require(not env.get(key, "").strip(), "unsupported_environment:" + key)
    require(a.stop_step == 40 and a.no_save is True and a.resume is False and not a.init,
            "mixed_v1_only_fresh_stop40_no_save_no_resume")
    return m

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prelaunch", action="store_true")
    args = ap.parse_args()
    require(args.prelaunch, "prelaunch_flag_required")
    verify_static_sources(verify_data=True)
    proof = verify_gpu_gate()
    print(json.dumps(dict(event="owner_cache_prelaunch_sources_and_unit_gate_verified", **proof)), flush=True)

def verify_gpu_gate(gate_dir=None):
    prior = _verify_inherited_gpu_gate(gate_dir)
    import combo_proofs as CP
    assert_modules({"combo_proofs": CP})
    existing = CP.verify()
    require(existing["passed"] is True, "existing_transpose_CLC_proofs_required")
    return {"inherited_units": prior, "existing_transpose_CLC": existing,
            "scope": "CPU-source admission for isolated fresh full40 only",
            "new_combo_GPU_executed": False, "training_admission": False}

if __name__ == "__main__":
    main()
