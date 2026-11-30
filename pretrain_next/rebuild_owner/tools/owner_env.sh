# source me: the owner/QuACK stack environment (same PYTHONPATH order as launch_extreme_v3_prod.sh / run_owner_generic.sh)
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
[ -f /opt/pretrain_next/deps/dg_env.sh ] && source /opt/pretrain_next/deps/dg_env.sh
export FA_CLC=1 KF_TE_SKIP_LAST=0 EPIC_QUACK_TILE=1cta_128x256
unset KF_TE_SPEC KF_MICRO
CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
export PYTHONPATH="${OWNER_EXTRA_PATH:+$OWNER_EXTRA_PATH:}$CO:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"
export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TRITON_CACHE_DIR=/opt/pretrain_next/rebuild_owner/cache/triton CUTE_DSL_CACHE_DIR=/opt/pretrain_next/rebuild_owner/cache/cute
export EPIC15A19_C_TILEMAP=/opt/pretrain_next/extreme_tp_20261129/results/SELECTED_MAP_C_ALL.json DEEPOPT_FUSED_TQ=1
