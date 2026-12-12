# File index

## Stable core

- `src/loop_o3/calibration.py`: odd-member center preservation, empirical two-tail scales, physical nonnegativity.
- `src/loop_o3/diffusion.py`: baseline, one residual block, shared two-pass block, independent two-block denoisers and DDIM residual sampler.
- `src/loop_o3/metrics.py`: median MAE/RMSE, unbiased CRPS, coverage, width, interval score.

## Recorded results

- `results/generator_attribution/summary.json`: four architectures × four generator seeds, raw/centered/calibrated, including trajectory metrics.
- `results/generator_attribution/calibration_without_center.json`: calibration-only fourth factorial arm; core distribution metrics.
- `results/generator_attribution/completeness_checks.json`: run completeness, finite/nonnegative samples and label alignment checks.
- `results/generator_full_ablation/contribution_review.json`: paired numerical changes for the original three structures.
- `results/generator_gpu_benchmark/results.json`: synchronized wall-clock samples, latency quantiles and incremental peak allocation.
- `results/sampling_step_ablation/summary.json`: fixed-weight 20/10/5-step quality and end-to-end timing.
- `results/paired_diffusion_multiseed/`: group diagnostics and unsuccessful calibration alternatives, predominantly the original MLP's earlier three-seed setup; do not silently compare them to four-seed loop aggregates.
- `results/tft_width56_shared/width56/`: predictor protocol and metrics.
- `results/environment.json`: actual experimental dependency versions.

## Archive map

|Question|Historical entry point|
|---|---|
|Data/TFT preparation|`train_teacher.py`, `train_teacher_large_mae.py`|
|TFT LSTM sharing|`run_loop_screen.py`, `run_loop_mid.py`, `run_width56_shared.py`|
|Paired diffusion|`loop_diffusion_paired.py`|
|Generator architectures|`run_generator_loop_ablation.py`, `run_single_residual_ablation.py`|
|Four-seed runs|`run_loop_generator_seeds.py`, `complete_generator_baselines.py`|
|Full factorial evaluation|`evaluate_attribution.py`, `evaluate_attribution_calonly.py`|
|Latency / sampling steps|`benchmark_generators_gpu.py`, `benchmark_sampling_steps.py`|
|Calibration negative results|`calibrate_seasons.py`, `calibrate_pred_levels.py`, `calibrate_shrinkage.py`|
|Leakage checks|`audit_large_teacher.py` (96-width predictor scope)|

`archive/experiments/runs/.../train*.py` preserves generated final experiment implementations; not all binaries or historical `runs/` outputs are included. See the reproduction guide before executing.
