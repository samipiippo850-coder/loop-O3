# Provenance and licensing status

This repository contains experiment-specific adaptations, generated research scripts, result snapshots and a small refactored core. No blanket license has been assigned to the author's new code by this packaging work. Contact the repository owner for reuse terms. This does not override upstream licenses.

- Domain TFT adaptation references https://github.com/shmh40/forecasto3 (MIT). The runtime TFT implementation is supplied by `pytorch-forecasting`; retain its license when redistributing it.
- Earlier time-series distillation exploration references the author's https://github.com/samipiippo850-coder/TimeDitilling---CNN and TimeDistill-related material. That work is not part of the final no-distillation diffusion pipeline. Archived inherited code must be used subject to its original terms.
- `archive/experiments/train_ozone.py` and related earlier utilities include/adapt Drifting loss code from https://github.com/lambertae/drifting. Final diffusion sampling does not depend on that loss, but the archive retains its upstream license notice in `third_party/`.
- Data: UCI Beijing Multi-Site Air Quality, https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data . Follow the data provider's attribution and license terms. Raw data is not redistributed in Git.
- Residual-corrective decomposition has prior work including CorrDiff, https://www.nature.com/articles/s43247-025-02042-5 . This repository is a small time-series experiment, not a CorrDiff reproduction.

Third-party license texts exported from the experimental checkout are retained under `third_party/`. Author identity and formal citations should be confirmed by the repository owner before a publication release.
