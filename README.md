# Keyframe MoE

> This repository trains the **small model of the video-editing model (剪辑模型)**:
> the Epode language models (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B), used for prompt rewrite and agent editing
> (editing and rewriting scripts). It is not a video-generation model.

Native multimodal mixture-of-experts models, built to scale: 500M now, then 1B, 3B and 7B.

Code only. Weights and data stay on the training machines.

- `kf12_model.py`, `kf12_cfg.json`: v12 model (tied embedding, own 49K BPE, native-resolution vision)
- `make_trainer.py`: generates `train_kf12.py` from the v11 trainer by asserted replacements
- `build_reels_v12.py`, `kf12_reels.py`: tokenized domain reels with evaluation 13-gram removal
- `convert_mm_v12.py`, `finevision_plan.json`: media shard conversion
- `bench_kf12.py`, `test_kf12.py`, `test_loader_kf12.py`: throughput bench and CPU tests
- `launch_kf12.sh`: smoke, stable and decay stages

## v13 / v14 text models

Latest status, charts and numbers: [`reports/PROGRESS_20261108.md`](reports/PROGRESS_20261108.md).

- `train_text13.py`, `kf13_opt.py`, `outer_sync.py`: text trainer (NorMuon, bf16 shadow weights, FA4, DiLoCo workers)
- `kf14_A_cfg.json`, `launch_1b14.sh`, `v14_1b_mix.env`, `go14_1b.sh`: the 1B MoE run
- `swiglu14.py`, `moe14.py`: fused SwiGLU Triton kernels (in production, `KF_FUSED_SWIGLU=1`)
- `moe_quack14.py`: SonicMoE-style expert path on quack kernels (correct, not yet faster)
- `test_fused14.py`, `prof_moe14.py`, `fp8_gemm_bench14.py`, `pause_measure14*.sh`: kernel tests and throughput measurements
- `build_text14.py`, `build_bench14.py`, `build_sci14.py`, `build_code14.py`, `fetch_data14.py`: data builders
- `audit14.py`, `qcheck14.py`, `sample14.py`, `judge14.py`: contamination, label and quality audits
- `eval_kf12.py`, `eval_hf14.py`, `run_baselines14.sh`: evaluation of our checkpoints and public models
- `retok14_cl100k.py`, `train_e06_mid.py`, `eval_e06.py`: mid-training of the 3.3B E06 checkpoint
- `make_report14.py`: regenerates `reports/charts/*.svg` from `reports/data/`
