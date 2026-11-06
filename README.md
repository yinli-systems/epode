# Keyframe MoE

Native multimodal mixture-of-experts models, built to scale: 500M now, then 1B, 3B and 7B.

Code only. Weights and data stay on the training machines.

- `kf12_model.py`, `kf12_cfg.json`: v12 model (tied embedding, own 49K BPE, native-resolution vision)
- `make_trainer.py`: generates `train_kf12.py` from the v11 trainer by asserted replacements
- `build_reels_v12.py`, `kf12_reels.py`: tokenized domain reels with evaluation 13-gram removal
- `convert_mm_v12.py`, `finevision_plan.json`: media shard conversion
- `bench_kf12.py`, `test_kf12.py`, `test_loader_kf12.py`: throughput bench and CPU tests
- `launch_kf12.sh`: smoke, stable and decay stages
