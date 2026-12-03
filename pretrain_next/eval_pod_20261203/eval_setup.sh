#!/bin/bash
# eval_setup.sh.
# Restore the evaluation stack from our md5-checked backups on /workspace (one read stream, health probe before each file, copy to local
# disk + md5 check, then unpack to /): stack_aux (keyframe-v12 HF port of the Epode model, tok17, lm_eval17.py), the omni-tide venv
# (torch + transformers + lm-eval 0.4.13), evalsci (run_sdp_safe.py, valsuite), the lm-eval datasets cache (hf_eval) and hub datasets,
# the 1B eval scripts (avg8, mbpp_lf task) and code-task reports. Caches forced to /opt. Log: /opt/eval_setup/setup.log
set -u; B=/workspace/newpod_backup_20261201; S=/opt/eval_setup; mkdir -p $S /opt/tmp /opt/cache /opt/hf_home; L=$S/setup.log
say(){ echo "$(date -u +%T) $*" >> $L; }
probe() { local s e; s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null || return 1; e=$(date +%s%N); [ $(( (e - s) / 1000000 )) -lt 5000 ]; }
get() {   # get TAR MD5SPEC: copy, md5-check, unpack
  local f=$1 m=$2 b; b=$(basename $f)
  until probe; do say "probe slow, waiting"; sleep 60; done
  nice -n 10 cp $f $S/$b || { say "COPY_FAIL $b"; return 1; }
  [ "$(md5sum < $S/$b | cut -c1-32)" = "$m" ] || { say "MD5_FAIL $b"; return 1; }
  nice -n 10 zstd -dc $S/$b | tar -xpf - -C / && say "RESTORED $b" || say "UNPACK_FAIL $b"
}
T=$B/tar; E=$B/evals_tars_20261202
for n in stack_aux venv_omnitide; do get $T/$n.tar.zst "$(cut -c1-32 $T/$n.tar.zst.md5)"; done
for n in evalsci_nomodels hf_eval_datasets hf_home_hub_datasets dense1b_evals_scripts eval_code_tasks_reports; do
  get $E/$n.tar.zst "$(grep " $n.tar.zst" $E/MD5SUMS | cut -c1-32)"; done
PY=/opt/omni-tide-20261102/.venv/bin/python
$PY -c "import torch, transformers, lm_eval; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0), 'tf', transformers.__version__, 'lm_eval', lm_eval.__version__)" >> $L 2>&1
ls /opt/keyframe-v12-20261106/hf17 /opt/keyframe-v12-20261106/tok17 >> $L 2>&1
say "SETUP_DONE"
