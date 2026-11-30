#!/bin/bash
# epic15a19 production launcher: Epode Epic, final architecture (see FINAL_ARCHITECTURE.json), 2xB300 pair.
# DEFAULT = PREFLIGHT ONLY. Training starts only with EPIC_GO=1, which requires explicit authorisation
# (no full 1T / S2c launch without it). Run on the new pod inside the GPU lock:
#   flock /opt/pretrain_next/.gpu_lock bash launch_production.sh            # preflight (CPU only)
#   EPIC_GO=1 STAGE=s1_stable flock /opt/pretrain_next/.gpu_lock bash launch_production.sh
# Long stages are run as resumable segments (SEG_STEPS per invocation); each segment resumes from the newest complete
# pair checkpoint (model, optimizer, router bias, RNG, data-loader state; resume equivalence verified at full size, see
# STABILITY_REPORT.md). No mid-run manual LR change; no DiLoCo.
set -euo pipefail
E=/opt/pretrain_next/epic15a19_20261129
STAGE=${STAGE:-s1_stable}
case "$STAGE" in s1_stable) SUF=;; s2_mid) SUF=_s2_mid_8k;; s3a_anneal_16k) SUF=_s3a_anneal_16k;; s3b_anneal_32k) SUF=_s3b_anneal_32k;; *) echo "unknown STAGE" >&2; exit 64;; esac
CFG=${CFG:-$E/configs/full_C_d3072_L26_e80x768k2${SUF}.json}   # stage configs differ only in seq and rope_theta_global
STACK=${STACK:-deepopt_c}        # deepopt_c = deepopt/code_owner (same owner/QuACK stack + config C of
                                 #   deepopt/README_zh.md: BIDIR collectives, NCCL Simple/64ch, fused transpose-quant, RMSNorm fork, fused routing,
                                 #   router post-processing, attention post-projection fusion), 185,415 tok/s (120-step AB/BA, +9.0% vs owner);
                                 # owner = code_owner/run_owner_generic.sh (170.0K tok/s); generic = code/run_full.sh (400-step validated fallback)
SCHED=${SCHED:-12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8}   # mixed micro 12x20+8x2 = 256 rows (owner / deepopt_c stacks)
TILEMAP=${TILEMAP:-1}            # 1 = C QuACK tile map (results/tilemap_c/SELECTED_MAP_C.json); preflight requires the passed full-model gate
MICRO=${MICRO:-8}; ACCUM=${ACCUM:-32}   # 1,048,576 tokens/step (validated). PRODUCTION_TRAINING_CONFIG.json lists the 2M-token option (not validated).
TOTAL_STEPS=${TOTAL_STEPS:-413800}      # S2c 433.9B tokens / 1,048,576 (see DATA_MIX_MANIFEST.json); 1T = 953,675
SEG_STEPS=${SEG_STEPS:-2000}
LR=${LR:-3e-4}; EMB_LR=${EMB_LR:-3e-4}; RB_LR=${RB_LR:-3e-3}; WARMUP=${WARMUP:-2000}
DECAY=${DECAY:-$((TOTAL_STEPS / 10))}   # WSD: last 10% linear decay (anneal stage s3 overlaps the decay)
REELS=${REELS:-/opt/pretrain_next/flagship_reels/$STAGE}   # built by the data pipeline (NOT built yet: DATA_MIX_MANIFEST gaps)
MIX=${MIX:?set MIX from DATA_MIX_MANIFEST.json stage_curriculum.$STAGE}
NAME=${NAME:-epic_C_${STAGE}}
OUT=$E/runs/$NAME
fail(){ echo "PREFLIGHT_FAIL: $*" >&2; exit 2; }
# ---- preflight (CPU) ----
[ -f "$CFG" ] || fail "missing cfg"
[ -d "$REELS" ] || fail "missing reels $REELS (data not built)"
python3 - "$CFG" "$STAGE" <<'EOF' || fail "cfg check"
import json,sys; c=json.load(open(sys.argv[1])); st=sys.argv[2]
# context plan decided by the 4K (s1) -> 8K (s2) -> 16K (s3a) -> 32K (s3b); global theta 1e6 -> 4e6 once at s3a
want = {'s1_stable': (4096, 1e6), 's2_mid': (8192, 1e6), 's3a_anneal_16k': (16384, 4e6), 's3b_anneal_32k': (32768, 4e6)}[st]
assert c['aux_alpha'] <= 1e-4 and c['softcap'] == 30.0 and c['rope_theta'] == 1e5 and (c['seq'], c['rope_theta_global']) == want, (st, c['seq'], c['rope_theta_global'], want)
print('cfg ok', {k: c[k] for k in ('d','n_layer','n_exp','top_k','exp_ff','shared_ff')})
EOF
free=$(df -B1 /opt | tail -1 | awk '{print $4}'); [ "$free" -gt $((400*1024**3)) ] || fail "need >=400 GiB free disk (3 rolling checkpoints of ~93 GB + 1 in flight)"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || fail "foreign GPU process"
if [ "$STACK" = deepopt_c ]; then
  TILEMAP=1   # config C was measured and gated with the C tile map
  python3 - $E <<'EOF3' || fail "deepopt config C gate not passed (deepopt/results/gate_dp120_c3_C{1,2}_vs_own120tm.json)"
import json,sys; E=sys.argv[1]
for r in ('dp120_c3_C1', 'dp120_c3_C2'):
    d=json.load(open(f"{E}/deepopt/results/gate_{r}_vs_own120tm.json"))['runs'][f'runs/{r}']
    assert d['numerics_passed'] is True and d['skipped_steps'] == 0, r
print('deepopt C gate ok')
EOF3
fi
if { [ "$STACK" = owner ] || [ "$STACK" = deepopt_c ]; } && [ "$TILEMAP" = 1 ]; then
  python3 - $E <<'EOF2' || fail "C tile map not admitted (results/tilemap_c/own30_C_m12_tm_gate.json); run with TILEMAP=0"
import json,sys; E=sys.argv[1]; d=json.load(open(f"{E}/results/tilemap_c/own30_C_m12_tm_gate.json"))
assert d[f"{E}/runs/own30_C_m12_tm/log.jsonl"]["numerics_passed"] is True
EOF2
fi
echo "PREFLIGHT_OK stage=$STAGE stack=$STACK tilemap=$TILEMAP cfg=$CFG steps=$TOTAL_STEPS lr=$LR warmup=$WARMUP decay=$DECAY"
[ "${EPIC_GO:-0}" = 1 ] || { echo "EPIC_GO not set: preflight only (needs authorisation)"; exit 0; }
# ---- one resumable segment ----
DONE=$(ls $OUT/step_*.pt.rank1.pt 2>/dev/null | sed 's/.*step_0*\([0-9]*\)\.pt.*/\1/' | sort -n | tail -1); DONE=${DONE:-0}
STOP=$(( DONE + SEG_STEPS < TOTAL_STEPS ? DONE + SEG_STEPS : TOTAL_STEPS ))
RES=(); [ "$DONE" -gt 0 ] && RES=(RESUME=1)
COMMON=(REELS=$REELS MIX=$MIX STEPS=$TOTAL_STEPS LR=$LR EMB_LR=$EMB_LR RB_LR=$RB_LR WARMUP=$WARMUP SAVE=1 SAVE_EVERY=2000
        KF_VAL_EVERY=1000 KF_VAL_DOCS=150 KF_STEP_AUDIT=1 DECAY_STEPS=$DECAY)
if [ "$STACK" = deepopt_c ]; then
  # all switches of config C; every other flag stays at the owner-stack value (deepopt/code_owner/run_owner_generic.sh = copy of
  # code_owner/run_owner_generic.sh with paths to deepopt/; runs and logs go to $E/runs, $E/logs as before)
  OWN=(KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$E/results/tilemap_c/SELECTED_MAP_C.json DP_RUNS_DIR=$E/runs DP_LOGS_DIR=$E/logs
       DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 DEEPOPT_FUSED_TQ=1
       DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1)
  exec bash $E/deepopt/code_owner/run_owner_generic.sh $NAME $CFG $MICRO $ACCUM $STOP "${COMMON[@]}" "${OWN[@]}" "${RES[@]}"
elif [ "$STACK" = owner ]; then
  OWN=(KF_MICRO_SCHEDULE=$SCHED); [ "$TILEMAP" = 1 ] && OWN+=(EPIC15A19_C_TILEMAP=$E/results/tilemap_c/SELECTED_MAP_C.json)
  exec bash $E/code_owner/run_owner_generic.sh $NAME $CFG $MICRO $ACCUM $STOP "${COMMON[@]}" "${OWN[@]}" "${RES[@]}"
else
  exec bash $E/code/run_full.sh $NAME $CFG $MICRO $ACCUM $STOP "${COMMON[@]}" KF_TE_FUSE_WGRAD=1 "${RES[@]}"
fi
