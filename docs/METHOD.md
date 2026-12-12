# Method and experiment interpretation

The pipeline retains the trained TFT at inference. A denoiser receives its normalized 6×56 hidden context, a noisy six-dimensional residual, and diffusion-time features. It predicts v. Sampling uses the cosine alpha schedule and deterministic DDIM transitions from random initial noise. Physical samples are `max(TFT_center + target_sd * residual, 0)`.

Center preservation subtracts the original sample median and adds the TFT point. For an even-sized ensemble, append that median before processing so asymmetric scaling plus clipping has an odd ensemble whose median remains the nonnegative point. This deterministic member is not an independent generated trajectory.

Empirical calibration uses the lower/upper ratios of observed error to generated quantile half-width, with a floor of 0.1 concentration units. Fit the 95th empirical percentile separately for each tail to target 90% marginal intervals. The calibration and check time segments must be passed explicitly. Time dependence and reuse of validation during model selection prevent a formal independent conformal guarantee here.

Loop has two meanings: tied LSTM layers in TFT; repeated residual hidden updates in the denoiser. Shared denoiser: `h <- h + 0.5 SiLU(W h+b)` twice. Independent version copies the first block initially but then optimizes separate parameters. A single residual update isolates residual connections from repeated computation.

Results indicate that center anchoring and calibration provide the largest practical improvements, while a single residual block obtains most of the small architecture gain. Repeated shared computation saves parameters relative to independent blocks, not compute operations. Do not attribute all pipeline improvements to loop.

Centering forces the point median to TFT, so its unchanged MAE is an invariant, not evidence of better learned forecasting. Calibration can improve coverage while harming peak/variogram metrics. The reported CRPS uses the unbiased ensemble pair term, not the empirical-distribution V-statistic.
