# Observable-value study contract

## Question

Given a surface downward-acceleration survey, which additional gravitational acquisition packages
improve target-state inference and sealed-line prediction under declared synthetic noise?

This is an optimistic matched-family screening study. It does not estimate UCC performance, compare
sensor technologies, or establish that any package is field-feasible.

## Spatial holdout

The study seals the complete maximum-north horizontal line before selecting channels. The
spatial-family identity is the horizontal east/north coordinate only. Every component, observation
height, deployment, and repeat at a sealed horizontal location remains outside inference.

The prediction target is the latent noiseless downward-acceleration field on that sealed surface
line. It is not a future instrument reading.

## Baseline and additions

The baseline is surface downward acceleration `g_d` on a 9×9 grid spanning ±20 m, with the sealed
line removed from fitting. Baseline peak signal-to-noise ratio is swept over 2 and 5.

Each addition is a declared acquisition package:

| Package | Scalar channels | Intervention |
| --- | --- | --- |
| Horizontal acceleration | `g_e`, `g_n` | Two additional acceleration components |
| Vertical gradient | `T_dd` | One gradient component |
| Cross gradients | `T_ed`, `T_nd` | Two gradient components |
| Second plane | `g_d` at `down = -1 m` | One additional acquisition height |

The tensor convention is `T_ij = ∂g_i/∂x_j` in an east-north-down frame. Acceleration uses `m/s²`;
gradients use `s⁻²`.

Package results are not intrinsic rankings of sensor technologies. Every result retains scalar
observation, component, location, and height counts.

## Noise and nuisance assumptions

Each scalar channel's noise is fixed from the maximum absolute response of one public reference
target—`-70,000 kg` at `(0, 0, 10) m`—on its declared grid and plane. Noise is never normalized to a
realized hidden truth. Added-channel peak SNR is swept over 0.5, 1, 2, 5, and 10.

Each scalar channel has independent Gaussian white noise and its own offset, east slope, north
slope, and deployment-offset nuisance block. Nuisance scales equal the channel's white-noise scale;
slope scales are expressed across the 10 m reference depth. Residuals and nuisance designs are
whitened by channel before joint inference.

The first study assumes independent component errors, perfect frame registration, Gaussian noise,
and no cross-channel environmental covariance. These are optimistic assumptions to be replaced by
instrument measurements, not claims about QSL.

## Truth, pairing, and randomness

M0 and M1 have equal prior probability. M1 truth states are drawn from the frozen 625-state
quadrature prior over horizontal location, depth, and anomalous mass. Every cell uses 100 M0 and 100
M1 realizations.

Hash-derived random substreams keep truth states and baseline observations identical across added
packages, added-channel SNRs, and loop order. The study therefore estimates paired incremental value.

## Metrics

The primary metric is the proper logarithmic score, in bits, of the true joint state in
`{M0} ∪ {M1 target states}`. Secondary metrics are:

- M1 detection and M0 false-positive rates at posterior `P(M1) ≥ 0.95`;
- posterior-mean horizontal localization, depth, and anomalous-mass error over every M1 trial;
- joint posterior entropy and boundary probability;
- sealed-line latent `g_d` root-mean-square error and 90% interval coverage.

Reports retain raw baseline and addition values plus paired absolute differences. Percentage change
is secondary and is suppressed for an unstable near-zero baseline. A log-score improvement is
resolved only when its paired 95% interval excludes zero and exceeds 0.1 bit. A predictive-RMSE
improvement is resolved only when its paired interval excludes zero and exceeds 5% of baseline.

## Provenance boundary

The canonical plan freezes axes, metrics, thresholds, observable schema, nuisance ratios, and seed
derivation under a scientific plan hash. Generated bundles also bind the clean code revision and
remain gitignored. A canonical bundle is accepted for documentation only after an independent
deterministic rerun produces the same identity.

These results are conditional synthetic evidence. They are not field performance, certified
exclusion, a calibrated predictor, or evidence of superiority over named external systems.
