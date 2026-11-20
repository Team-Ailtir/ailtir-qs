# UCC meeting brief

## Proposed decision

The first product question is not generic underground mapping. It is:

> Given a proposed survey, which target classes remain plausible, what can be conditionally excluded,
> and which next observation is worth collecting?

The current demonstration answers that question only under declared synthetic assumptions. It does
not claim UCC instrument performance or a partnership.

## What is executable now

- Analytic Newtonian reference responses for an idealized spherical cavity and infinite horizontal
  tunnel.
- Seeded synthetic acquisitions that distinguish locations, independent deployments, technical
  repeats, white noise, and shared deployment drift.
- Bayesian comparison of no target against one negative anomalous mass, retaining the complete
  discrete posterior and reporting structural radius-density ambiguity.
- A content-addressed design sweep over grid spacing, deployments, synthetic signal-to-noise ratio,
  and target position.
- A paired observable-value sweep over acceleration components, gradient components, and a second
  observation height, with complete horizontal-location holdout and channel-specific SI noise.
- Instrument, metadata, calibration, public-data, and commercial-pilot contracts.

Every synthetic artifact is labeled `SYNTHETIC_CONDITIONAL`, meaning conditional on the declared
forward and noise models and not evidence of QSL field performance.

## Candidate measurements to discuss

The table gives the smallest tested added-channel SNR that improved both joint-state log score and
sealed-line latent-field RMSE across baseline SNR 2 and 5. Noise ceilings use the synthetic reference
target (`-70,000 kg` at 10 m depth), not UCC performance.

| Candidate package | Minimum tested SNR | Conditional noise ceiling | Held-out RMSE reduction | Question for UCC |
| --- | ---: | ---: | ---: | --- |
| Horizontal acceleration `g_e`, `g_n` | 1 | 1.67 µGal/component | 17% | Can the system return registered horizontal components at or below this noise? |
| Cross-gradients `T_ed`, `T_nd` | 2 | 2.01 E/component | 26–27% | Which off-diagonal gradient components are measured and in which frame? |
| Vertical gradient `T_dd` | 5 | 1.87 E | 28–33% | Is a calibrated vertical gradient available at this noise? |
| Second-height `g_d`, 1 m above reference | 2 | 1.93 µGal | 8–11% | Can the instrument repeat a registered line at controlled height? |

These are acquisition packages with different scalar counts and operating burdens, not an intrinsic
technology ranking. The first meeting should determine which are physically available, their actual
noise spectra and covariance, and the cost of acquiring each.

## Inputs that plug into the model

| UCC input | Model component it selects or calibrates |
| --- | --- |
| Gravimeter, gradiometer, or both | Observable and forward/likelihood family |
| Scalar, vector, gradient, or tensor output | Exact observation operator |
| SQUID/proof-mass architecture and transfer calibration | Raw-output-to-SI-unit model |
| Measured noise spectrum and Allan deviation | Noise covariance and integration-time relationship |
| Sampling, filtering, timestamps, bandwidth, and settling time | Temporal operator and feasible survey actions |
| Bias, scale, drift, relocation repeatability | Nuisance hierarchy and deployment covariance |
| Tilt, vibration, magnetic, temperature, pressure, and heading response | Environmental covariates and discrepancy model |
| Position, elevation, and orientation uncertainty | Station and terrain-correction uncertainty |
| Known target geometry, material, water state, and terrain | Calibration truth and model discrepancy |
| Conventional instrument or current workflow | Scientific and commercial comparator |
| Customer decision and costs of each error | Loss function and success criterion |
| Data, derived-model, synthetic-data, and commercial rights | Reusable product boundary |

## Questions to resolve

### Instrument and observations

- What physical observable will the deployed system return, and is the intended architecture a
  gravimeter, gradiometer, or both?
- Which transfer calibrations exist today, and which published figures are targets rather than
  achieved measurements?
- What noise spectrum or Allan deviation has been measured, under which configuration and
  conditions?
- What are the current cadence, timestamp accuracy, bandwidth, filtering, settling time, and usable
  integration-time range?
- Which drift, relocation, tilt, vibration, magnetic, temperature, pressure, and heading tests have
  been run?

### Calibration evidence

- Are raw repeated measurements available at a reference monument or independently known target?
- Which candidate sites have surveyed 3D geometry, material and groundwater state, and accurate
  terrain?
- Which repeats are independent redeployments rather than repeated samples without relocation?
- Is a conventional gravimeter, gradiometer, or current geophysical workflow available as a
  comparator?
- Can complete locations or lines be sealed before collection for prospective evaluation?
- Are raw output, corrections, exclusions, configuration changes, and failed acquisitions retained?

### Commercial and spinout boundary

- Which first decision matters enough to pay for: target localization, drilling placement,
  additional-investigation triage, or conditional exclusion before construction?
- What target size/depth classes, survey-area constraints, error costs, and survey-time costs define
  that decision?
- Who owns existing and future measurements, instrument IP, calibration parameters, synthetic
  corpora, trained models, and audit outputs?
- Can derived models be reused across customers and application fields, and what publication,
  sublicensing, exclusivity, territory, and retention terms apply?

## Proposed bounded pilot

1. Characterize stationary and redeployment noise, drift, transfer uncertainty, and environmental
   response from raw records.
1. Select one independently surveyed cavity-like target and one matched no-target or far-field
   control.
1. Use measured noise and target scale to calculate grid, dwell, and independent-deployment counts.
1. Collect registered position, elevation, orientation, time, environment, configuration, raw
   output, corrections, exclusions, and conventional-comparator data.
1. Seal complete positions or lines prospectively before model fitting.
1. Evaluate calibration coverage, target/no-target discrimination, localization, ambiguity,
   withheld prediction, comparator performance, and failure cases.

The commercial deliverable would be a conditional detection envelope, posterior target map,
ambiguity set, recommended next observation, and audit record for one bounded customer decision.
Field performance, superiority, certified exclusion, a reusable predictor, and an active survey
agent remain unavailable until prospective pilot evidence supports them.
