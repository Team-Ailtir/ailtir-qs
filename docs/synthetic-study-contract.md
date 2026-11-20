# Synthetic study contract

## Question

Given surface measurements of downward gravity anomaly, can the system detect and localize one
cavity-like anomalous mass, and what remains fundamentally unknowable?

## Structural identifiability

For the exterior uniform-sphere model,

```text
anomalous_mass = (4 / 3) × pi × radius³ × density_contrast
```

Exterior gravity identifies anomalous mass, not radius and density contrast separately. The first
inversion therefore estimates east, north, depth, and anomalous mass plus background nuisance terms.
It reports this structural non-identifiability explicitly. A radius-density ambiguity family may be
generated only after a declared density range or independent density prior is supplied; the current
engine does not invent one.

## Competing hypotheses

- `M0`: no cavity; spatial background and deployment nuisance terms only.
- `M1`: one negative spherical anomalous mass plus the same nuisance model.

The initial recovery lane remains limited to downward gravity anomaly in m/s². The separate
[observable-value study](observable-value-study-contract.md) screens acceleration components,
gradient components, and a second observation height under explicit synthetic assumptions; it does
not promote any of them to an achieved instrument capability.

## Synthetic design axes

- Reference depth: `10 m`; reference anomalous mass: `-70,000 kg`; sphere radius used only to
  generate matched-family synthetic observations: `2 m`.
- Survey half-width relative to reference depth: `2D`.
- Grid spacing: `D`, `D/2`, and `D/4`, approximately 5×5, 9×9, and 17×17 grids.
- Centred and off-centre targets.
- Independent deployments: 1, 3, and 5.
- Signal-to-noise ratio: 0.5, 1, 2, 5, and 10, where signal is peak absolute anomaly.

The canonical plan gives common offset, deployment offset, and each spatial slope across one
reference depth a prior standard deviation equal to the white-noise standard deviation. These are
dimensionless synthetic nuisance assumptions hashed into the plan, not estimates of QSL behavior.
The model prior is `P(M1)=0.5`, and detection is predeclared as posterior `P(M1) >= 0.95` rather than
tuned against the same simulations.

Signal-to-noise ratios are dimensionless synthetic assumptions. Absolute QSL noise must not be
invented. Repeats within one deployment remain correlated technical observations. Dwell time does
not imply square-root noise reduction until an empirical noise-versus-integration-time or Allan
deviation curve is supplied.

## Initial likelihood

```text
observation = target_response
            + common_offset
            + east_background_slope
            + north_background_slope
            + deployment_offset
            + declared Gaussian white noise
```

The model-discrepancy lane generates observations from an exact infinite horizontal cylinder and
fits the point-anomalous-mass model. Cylinder radius is chosen so its analytical centreline peak
matches the reference point-mass peak. This exposes geometry discrepancy without confounding it with
trivial signal amplitude. It is an infinite-axis limiting case, not a finite-tunnel approximation.

## Posterior and diagnostics

The first engine uses a deterministic discrete posterior over east, north, depth, and anomalous
mass with stable log-likelihood normalization. It records:

- Normalized posterior, marginal intervals, parameter correlations, and multimodality.
- Posterior predictive values at withheld complete lines or an outer spatial ring.
- Bias and RMSE for location, depth, and anomalous mass.
- Posterior-width to prior-width ratio and boundary mass.
- Coverage of 50%, 90%, and 95% intervals.
- Depth-mass correlation and radius-density non-identifiability status.
- `M1` versus `M0` evidence, false-positive rate, and grid-refinement stability.
- Plan, model, seed, code, and synthetic-assumption identity.

The current matched-family study repeats fixed, declared reference truths; it is not a full
simulation-based-calibration draw from the prior. Detection and parameter-interval coverage receive
binomial uncertainty rather than being reported as exact rates. Held-out observation coverage is
averaged across independent realizations with Monte Carlo standard error because points sharing a
deployment are correlated and are not independent binomial trials.

## Conditional detection envelope

Each design reports sensitivity at a declared false-positive rate, localization error, interval and
withheld-prediction coverage, ambiguity status, measurement count, and deployment count. Any success
policy is an illustrative synthetic benchmark—not a commercial or field guarantee.

## Survey-design boundary

The future planner chooses the next feasible location and whether it is an independent deployment or
technical repeat. Dwell time becomes an action only after empirical noise-time calibration. Utility
is expected reduction in a predeclared customer decision loss minus time and movement cost.

Fixed-grid, random-location, posterior-variance, and dense-grid reference policies are required
before any learned policy. RL remains deferred until the observation oracle is calibrated and real
field results can audit oracle drift and proposal outcomes.
