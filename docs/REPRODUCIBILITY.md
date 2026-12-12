# Reproduction status

## Available now

1. Install the small `loop_o3` package and run invariant/architecture tests.
2. Run `python scripts/summarize_results.py` to recompute seed aggregates from checked-in JSON.
3. Inspect result records, measured timing arrays, training caps and historical scripts.

These actions do **not** independently reproduce training or rerun validation against raw samples, which are not included in Git.

## Historical workspace

Archived scripts were executed from one working directory with sibling Python modules and `runs/` paths. They may execute training at module import, use CUDA explicitly, and depend on generated script files at historical paths. They are a provenance archive, not a public stable API. Use a separate virtual environment, never import archive scripts casually.

For the raw dataset, from repository root:

```bash
python scripts/download_data.py
```

For archived experiments, the dataset must be available at `archive/experiments/data/raw/beijing.zip` (or change the configured historical path). Commands below are documented in dependency order; they require the dependencies/artifacts listed, and have not been validated from an empty clone as a single complete pipeline.

```bash
cd archive/experiments
# Broad TFT/loop comparisons; creates several widths, not just the final one:
python run_loop_screen.py
python run_loop_mid.py
python run_width56_shared.py
# Generator training needs the final TFT prediction/hidden caches:
python loop_diffusion_paired.py
python run_generator_loop_ablation.py
python run_loop_generator_seeds.py
python complete_generator_baselines.py
python run_single_residual_ablation.py
# Must have all required weights and sample archives before these:
python evaluate_attribution.py
python evaluate_attribution_calonly.py
```

The generator controllers generate historical scripts under `runs/`. Existing completed run metrics are skipped by several controllers. Back up a workspace before changing paths or rerunning. Evaluation scripts write their own result files; checked-in `results/` is a separate immutable snapshot.

`requirements-research.txt` records the actual Python 3.12 environment. Install GPU-compatible PyTorch separately (historically `2.8.0+cu128`). Do not reinstall GPU packages blindly into a managed environment.

## Missing binary resources

`artifacts/manifest.json` inventories the final TFT checkpoint, fitted dataset serialization, and representative denoiser states/metadata. These are currently retained in the private experiment workspace, not available through an invented public download URL. A maintainer must publish artifacts with checksums or rerun training before a user can execute pretrained inference. Pickle-containing checkpoints are trusted-workspace artifacts, not safe for untrusted loading.

## New core API

`loop_o3.diffusion.Denoiser` has state-dict keys matching the four archived denoisers. `sample_residuals` expects already standardized TFT features and returns normalized residuals. Convert back with the training target standard deviation and TFT physical point, clip to nonnegative, then call the calibration utilities if using the archived postprocessing protocol.

## Validation boundaries

Do not claim SOTA, independent test confirmation, formal conditional coverage, or GPU acceleration from parameter sharing. Eight of sixteen architecture runs reached their step cap. The package refactor is tested for invariants and weight compatibility; full research training is not rerun as part of repository assembly.
