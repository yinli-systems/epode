#!/bin/bash
# Run the whole CPU self-test. usage: run_all_checks.sh [PYTHON] [HELDOUT_DIR]
#   PYTHON       interpreter with checks/requirements.txt installed (default python3)
#   HELDOUT_DIR  real text samples as jsonl (e.g. a copy of /opt/keyframe-v12-20261106/tok/heldout); optional
set -u
H=$(cd "$(dirname "$0")" && pwd); PY=${1:-python3}; T=${2:-}
W=${SELFTEST_WORK:-${TMPDIR:-/tmp}/pretrain_next_selftest}
PREFLIGHT_PY=$PY $PY -W ignore $H/selftest_all.py --work "$W" ${T:+--texts "$T"} 2>&1 | grep -v -E "PyTorch|NotOpenSSL|warnings.warn"
