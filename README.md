# Quantum gravity survey platform

An auditable, uncertainty-aware platform for designing and interpreting subsurface gravity surveys.

The immediate use case is a potential collaboration around University College Cork's publicly
announced Quantum Sensing Laboratory. Public sources describe a planned SQUID-readout quantum
gravimeter for subsurface geo-engineering, but do not establish its achieved sensitivity,
architecture, field performance, or calibration corpus. This repository therefore separates what
can be built from public physics today from the measurements and instrument facts a partner must
supply later.

No partnership with UCC is claimed.

## The product loop

```text
target geometry and density
        ↓
Newtonian gravity / gravity-gradient model
        ↓
instrument and environmental observation model
        ↓
measurements → Bayesian inversion → posterior target hypotheses
        ↑                              ↓
real-result audit ← recommended next measurement / survey design
```

The intended commercial output is decision support: which target classes remain plausible, what a
survey can detect under declared conditions, and which next observation is worth collecting. A
simulated detection floor is never presented as a field guarantee.

## What public evidence enables

- Analytic forward models for idealized spherical cavities and infinite horizontal tunnels, with
  further target geometries added only when a current use case requires them.
- Synthetic recovery and non-identifiability studies.
- Survey geometry, spacing, repeat, and dwell-time sensitivity studies.
- Use of public geology, terrain, borehole, karst, magnetic, and electromagnetic data as declared
  priors or covariates.
- A precise instrument and calibration-data contract for the UCC discussion.

Public Tellus measurements are not QSL gravimeter measurements and are not calibration data.

## What remains unknown

The public record does not yet establish whether the QSL instrument is a gravimeter, a gravity
gradiometer, or both; its proof-mass and SQUID transfer architecture; achieved noise spectrum;
bandwidth; drift; tilt and vibration response; settling time; operating cadence; or field-ready
cryogenic requirements. It also does not expose paired raw measurements over independently known
subsurface targets.

Those are explicit inputs to the platform rather than values the software will invent. See the
[instrument input contract](docs/instrument-input-contract.md) and
[calibration pilot](docs/calibration-pilot.md). The
[public data contract](docs/public-data-contract.md) separates candidate sites and covariates from
calibration evidence, while the [synthetic study contract](docs/synthetic-study-contract.md) freezes
the first inversion and detection-envelope question.

## Build order

1. Source and instrument contracts with exact provenance and unknown-state support.
1. Unit-tested gravity and gravity-gradient reference models.
1. Synthetic Bayesian recovery and identifiability studies.
1. Conditional detection envelopes and optimal survey design.
1. Meeting-ready executable report and commercial pilot specification.
1. Calibrated predictor after paired measurements arrive.
1. Active survey agent after the oracle and real-result audit are validated.

## Development

```sh
uv sync --locked --all-groups
uv run qsl-platform --version
uv run qsl-platform sphere-response \
  --radius-m 2 \
  --depth-m 10 \
  --density-contrast-kg-m3 -2000
uv run qsl-platform synthetic-study \
  --code-identity "$(git rev-parse HEAD)" \
  --realizations 100
uv run qsl-platform cylinder-stress \
  --code-identity "$(git rev-parse HEAD)" \
  --realizations 100
uv run pytest
```

The sphere command is an analytic exterior reference calculation in a local east-north-down frame.
Its inputs are explicit synthetic assumptions and its output is not a field prediction.

The reference physics layer also includes an exact infinite-horizontal-cylinder anomaly for long,
straight tunnel hypotheses. It reports anomalous line mass rather than inventing a finite total mass
and must not be used near tunnel endpoints.

The synthetic study layer constructs registered surface grids and seeded `M0`/`M1` observations.
Independent deployments and technical repeats retain separate identities, and shared deployment
offsets are not mistaken for independent white-noise samples. Signal-to-noise inputs remain
dimensionless synthetic assumptions until UCC supplies measured noise and integration-time data.

The first inverse model compares `M0` (no target) with `M1` (one negative point anomalous mass) on
an explicit discrete prior. It integrates declared Gaussian common-offset, spatial-background, and
deployment nuisance terms analytically and returns model evidence plus the full conditional target
posterior. It infers anomalous mass, location, and depth—not separate cavity radius and density,
which exterior gravity cannot identify without an independent constraint. These are synthetic
method checks, not claims about QSL field performance.

The synthetic-study command sweeps grid spacing, independent deployments, declared peak
signal-to-noise ratio, and centred versus off-centre targets. It writes a content-addressed bundle
under the ignored `outputs/` directory. One hundred realizations per cell is the meeting-study
configuration; smaller values are for software smoke checks only. Held-out noisy prediction on a
complete spatial line is generated from the full `M0`/`M1`, target-state, background, shared
deployment, and future-white-noise posterior mixture. Held-out outcomes are unavailable to the
prediction API until scoring.

The cylinder-stress command deliberately generates data from an infinite horizontal cylinder and
fits the point-mass inverse model. Its peak signal is matched to the reference sphere so failures
reflect geometry mismatch rather than trivial amplitude mismatch. It reports line mass only, never
invented cylinder total mass or point-parameter coverage, and is not a finite-tunnel performance
claim.

The [UCC meeting brief](docs/ucc-meeting-brief.md) maps every partner question to the model component
it would select or calibrate and defines the bounded calibration pilot this repository is preparing.

Python 3.13 is used for development; 3.13 through 3.15 are supported. Local inputs, generated
results, private plans, and meeting notes remain gitignored.
