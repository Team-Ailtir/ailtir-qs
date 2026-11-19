# Ailtir QS

Auditable decision software for quantum gravity surveys.

Ailtir QS connects target hypotheses, Newtonian forward physics, correlated instrument observations,
Bayesian inversion, sealed prediction, and survey design. Its job is not merely to produce an
underground map. It answers three operational questions:

1. Which target classes remain plausible?
1. What can this survey conditionally exclude?
1. Which next observation is worth collecting?

The immediate use case is a potential collaboration around University College Cork's publicly
announced Quantum Sensing Laboratory. No UCC partnership or achieved instrument performance is
claimed.

## Why this exists

A confident inversion can still be physically wrong. Ailtir QS therefore keeps detection,
localization, parameter uncertainty, prediction, and model discrepancy separate:

```text
target geometry and density
        ↓
Newtonian forward model
        ↓
instrument + environment observation model
        ↓
measurements → Bayesian inversion → posterior target hypotheses
        ↑                              ↓
sealed-result audit ← recommended next observation
```

The commercial output is a decision record: posterior target map, ambiguity set, conditional
detection envelope, recommended next measurement, comparator analysis, and complete provenance.

## What works now

- Exact exterior reference models for a uniform sphere and infinite horizontal cylinder.
- Seeded survey generation with common background, spatial slopes, deployment drift, and white
  noise kept distinct.
- Bayesian `M0` versus `M1` inversion over location, depth, and anomalous mass.
- Explicit radius-density structural non-identifiability.
- Full posterior prediction on a sealed spatial line, including model, target, nuisance, deployment,
  and future measurement uncertainty.
- Geometry-mismatch testing: cylinder truth evaluated through a point-mass inverse model.
- Content-addressed scientific bundles and a reproducible UCC meeting package.

## Verified synthetic evidence

The current authenticated local studies contain 13,500 matched-model realizations and 1,200
geometry-stress realizations. They are synthetic and conditional on the declared models—not QSL
field measurements.

| Peak synthetic SNR | Smallest tested useful survey | Minimum detection | Held-out 90% coverage |
| ---: | ---: | ---: | ---: |
| 0.5 | No tested design succeeded | — | — |
| 1 | 867 measurements | 100% | ≥89.3% |
| 2 | 243 measurements | 100% | ≥89.1% |
| 5 | 75 measurements | 100% | ≥89.1% |
| 10 | 25 measurements | 100% | ≥91.4% |

The selected cells require at least 95% detection at both target positions and no more than 5%
synthetic false positives. Zero observed false positives in 100 trials still has an approximate 3.7%
upper 95% Wilson bound.

The most important result is the failure test. At SNR 5, every peak-matched cylinder target is
detected, while point-mass held-out 90% coverage falls to 33–80% depending on orientation and
position. Detection confidence therefore does not validate geometry.

The source bundles remain ignored local outputs by repository policy:

- Matched study: `9e5f1c8bef84a629d9901b72650272499925f91baf17a9cbc6654850849964fb`
- Geometry stress: `a39619d14109d02fc1b14e1de51e33a96b8e42de898649765e06aa3ca2746254`

## What UCC needs to establish

Public sources do not establish the final observable, achieved sensitivity, transfer calibration,
bandwidth, Allan deviation, drift, environmental response, operating cadence, or paired
known-target measurements. These remain typed partner inputs rather than invented constants.

The meeting should resolve:

- Gravimeter, gradiometer, or both; scalar, vector, gradient, or tensor output.
- Raw SQUID/proof-mass output to SI-unit transfer calibration.
- Noise spectrum, Allan deviation, sampling, filtering, timing, bandwidth, and settling time.
- Bias, scale, relocation, tilt, vibration, magnetic, temperature, and pressure response.
- A known target and matched control with independently established geometry and material state.
- Raw output, corrections, exclusions, failed acquisitions, and a conventional comparator.
- The first paid decision and its false-positive, false-negative, movement, and time costs.
- Rights to measurements, derived parameters, synthetic corpora, trained models, and commercial use.

See the [instrument contract](docs/instrument-input-contract.md),
[calibration pilot](docs/calibration-pilot.md), [public-data contract](docs/public-data-contract.md),
[synthetic study contract](docs/synthetic-study-contract.md), and
[UCC meeting brief](docs/ucc-meeting-brief.md).

## Run the platform

Development uses CPython 3.13 and supports 3.13 through 3.15.

```sh
uv sync --locked --all-groups
uv run ailtir-qs --version

uv run ailtir-qs sphere-response \
  --radius-m 2 \
  --depth-m 10 \
  --density-contrast-kg-m3 -2000

uv run ailtir-qs synthetic-study \
  --code-identity "$(git rev-parse HEAD)" \
  --realizations 100

uv run ailtir-qs cylinder-stress \
  --code-identity "$(git rev-parse HEAD)" \
  --realizations 100

uv run ailtir-qs meeting-package \
  --code-identity "$(git rev-parse HEAD)" \
  --matched-bundle outputs/ailtir-qs-synthetic/<bundle-hash> \
  --stress-bundle outputs/ailtir-qs-cylinder-stress/<bundle-hash>
```

Scientific commands require a clean Git checkout and bind generated outputs to that revision. Local
data, generated results, meeting packages, private plans, and downloaded evidence remain gitignored.

## Scientific boundaries

- Exterior gravity identifies anomalous mass, not radius and density separately.
- An infinite cylinder is a limiting long-tunnel geometry, not a finite-tunnel field claim.
- Public magnetic, electromagnetic, terrain, geology, and borehole data are priors or covariates—not
  QSL gravimeter calibration measurements.
- A synthetic detection floor is not a field guarantee or certified non-detection.
- A simulation-trained surrogate learns the simulator until paired field measurements calibrate it.

## Repository

```text
src/ailtir_qs/               Physics, inference, studies, and reporting
docs/                        Current scientific and pilot contracts
tests/                       Public-behaviour and numerical-conformance tests
.github/workflows/           Locked CI, package, and container gates
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for the complete development and
scientific-integrity contract.
