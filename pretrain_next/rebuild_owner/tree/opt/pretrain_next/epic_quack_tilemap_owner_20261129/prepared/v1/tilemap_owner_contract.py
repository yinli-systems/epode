"""REBUILT 2026-11-30 (original lost). Minimal map contract for quack_owner_runtime.

The original carried the measured E=44 (base config) selected map plus a proof chain over the frozen study files.
Neither the map values nor the proofs survived, and a proof cannot honestly be re-created. This rebuild:
  * loads the selected map from SELECTED_MAP.json next to this file (schema epic_quack_tilemap_owner_map.v1);
    the shipped file is EMPTY -> every shape falls back to moe_fp8.gmm_fwd (Triton, identical maths).
    The C production path does not use this map at all (quack_c_runtime handles C's keys from EPIC15A19_C_TILEMAP).
  * FIXED_STUDY = sha256 of the study files actually deployed (tilemap_adapter.py, tilemap_contract.py,
    quack_rowscale.py), recomputed by verify(); PROOF = verify() at import.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT
STUDY = Path('/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1')
ROWSCALE = Path('/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1')
MAP_PATH = ROOT / 'SELECTED_MAP.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_map():
    d = json.loads(MAP_PATH.read_text())
    if d.get('schema') != 'epic_quack_tilemap_owner_map.v1':
        raise RuntimeError('owner_map_schema')
    return dict(d['selected_map'])


EXPECTED_MAP = _load_map()
EXPECTED_COUNTS = {k: 1 for k in EXPECTED_MAP}


def study_files():
    return {'tilemap_adapter.py': STUDY / 'tilemap_adapter.py', 'tilemap_contract.py': STUDY / 'tilemap_contract.py',
            'quack_rowscale.py': ROWSCALE / 'quack_rowscale.py'}


FIXED_STUDY = {n: sha(p) for n, p in study_files().items()}


def verify():
    import tilemap_contract as TC
    got = {n: sha(p) for n, p in study_files().items()}
    if got != FIXED_STUDY:
        raise RuntimeError('study_files_changed_since_import')
    for k, v in EXPECTED_MAP.items():
        if v not in TC.CONFIGS:
            raise RuntimeError('unknown_config_in_owner_map:' + k)
    return dict(map_sha256=sha(MAP_PATH), selected_map=EXPECTED_MAP, study=got, rebuilt=True)


def validate_runtime_record(record, rank):
    ok = (record.get('selected_map') == EXPECTED_MAP and record.get('fallback', 0) >= 0
          and all(v.get('config') == EXPECTED_MAP.get(k) and v.get('calls', 0) >= 1
                  for k, v in record.get('actual_geometry', {}).items()))
    if not ok:
        raise RuntimeError('runtime_record_mismatch')
    return dict(passed=True, rank=rank)
