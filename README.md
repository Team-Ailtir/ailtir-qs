# Ailtir QS

Auditable software for designing and interpreting gravity surveys made with quantum sensors.

## The problem

An underground object differs in density from the surrounding ground. That density contrast creates
a gravitational anomaly:

```math
\Delta \mathbf{g}(\mathbf{x}) = G \int_V \Delta \rho(\mathbf{r})
\frac{\mathbf{r}-\mathbf{x}}{\lVert \mathbf{r}-\mathbf{x} \rVert^3}\,dV
```

A sensor samples this field at selected positions. Its output also contains calibration error,
environmental response, drift, and noise:

```math
\mathbf{y} = h(\text{target},\ \text{survey},\ \text{instrument})
+ \text{nuisance effects} + \text{noise}
```

The inverse problem is to infer the target from `y`. It is not generally unique: different target
geometries and density distributions can produce similar measurements. A confident detection is
therefore not proof that the assumed geometry is correct.

Ailtir QS computes:

1. which target hypotheses remain plausible;
1. what the observations can conditionally exclude;
1. where another observation would reduce uncertainty most.

## System boundary

| Layer | Input | Output |
| --- | --- | --- |
| Forward physics | Target geometry and density contrast | Gravity anomaly at survey positions |
| Observation model | Anomaly, instrument response, environment | Predicted sensor readings |
| Inference | Readings and declared uncertainties | Posterior over target hypotheses |
| Prediction | Posterior and sealed locations | Calibrated predictive intervals |
| Survey design | Current posterior and operating costs | Recommended next observation |
| Audit | Real result and complete provenance | Error, coverage, and model-drift record |

The repository implements the forward, observation, inference, prediction, synthetic survey design,
and audit-record foundations. Real instrument calibration remains a required input.

## Implemented models

- Exact exterior gravity for a uniform sphere.
- Exact gravity for an infinite horizontal cylinder, used only as a long-tunnel limit.
- Seeded synthetic acquisition with background, spatial slope, deployment drift, and white noise.
- Bayesian comparison of no-target `M0` against target-present `M1`.
- Inference over target position, depth, and anomalous mass.
- Full posterior prediction on a sealed spatial line.
- Stress testing with cylinder truth and a point-mass inverse model.
- Content-addressed result bundles and meeting reports.

Exterior sphere measurements identify anomalous mass—`density contrast × volume`—but do not
separately identify radius and density without additional information.

## Synthetic results

The authenticated local studies contain 13,500 matched-model realizations and 1,200
geometry-mismatch realizations. These results are conditional on the simulated models and are not
measurements of UCC hardware.

| Peak synthetic SNR | Smallest tested useful survey | Minimum detection | Held-out 90% coverage |
| ---: | ---: | ---: | ---: |
| 0.5 | No tested design succeeded | — | — |
| 1 | 867 measurements | 100% | ≥89.3% |
| 2 | 243 measurements | 100% | ≥89.1% |
| 5 | 75 measurements | 100% | ≥89.1% |
| 10 | 25 measurements | 100% | ≥91.4% |

A useful design requires at least 95% detection at both tested target positions and no more than 5%
false positives.

```mermaid
flowchart LR
    A[Peak-matched cylinder truth] --> B[Point-mass inversion]
    B --> C[Target detection: 100%]
    B --> D[Held-out 90% coverage: 33–80%]
    C --> E[Anomaly probably exists]
    D --> F[Assumed geometry is not calibrated]
```

At SNR 5, every tested cylinder target is detected, but held-out coverage under the wrong point-mass
geometry falls to 33–80%. Detection and physical-model validity must therefore be tested separately.

### Which additional measurements help?

A paired synthetic study added one acquisition package to the same surface `g_d` baseline. A
package is listed at the smallest tested channel SNR where both joint-state log score and sealed-line
latent-`g_d` RMSE improved with paired 95% intervals excluding zero. The threshold was the same for
baseline SNR 2 and 5.

| Additional package | Minimum tested channel SNR | Reference noise ceiling | Held-out RMSE reduction | Horizontal-error reduction | Main ambiguity constrained |
| --- | ---: | ---: | ---: | ---: | --- |
| Horizontal acceleration `g_e`, `g_n` | 1 | ≤1.67 µGal/component | 17% | 27–38% | Lateral position |
| Cross-gradients `T_ed`, `T_nd` | 2 | ≤2.01 E/component | 26–27% | 34–47% | Lateral position and depth |
| Vertical gradient `T_dd` | 5 | ≤1.87 E | 28–33% | 41–47% | Depth and anomalous mass |
| Second-plane `g_d` at 1 m above reference | 2 | ≤1.93 µGal | 8–11% | 7–12% | Depth and anomalous mass |

Noise ceilings are conditional on a `-70,000 kg` point anomalous mass at 10 m depth and the declared
9×9 grid. `1 µGal = 10⁻⁸ m/s²`; `1 E = 10⁻⁹ s⁻²`. The percentages describe matched-model synthetic
improvement in predicting a noiseless held-out field, not UCC sensitivity or field accuracy. Each
package has a different scalar measurement count and acquisition burden, so this is not an intrinsic
sensor-technology ranking.

Source bundle identities:

- Matched model: `9e5f1c8bef84a629d9901b72650272499925f91baf17a9cbc6654850849964fb`
- Geometry mismatch: `a39619d14109d02fc1b14e1de51e33a96b8e42de898649765e06aa3ca2746254`
- Observable value: `47ef1f898a7d3936ded3e25010693854722ef055be2fefc232b24a3a45bdfcd3`

### Commercial implication

- Independent physical observables can constrain target properties that one gravity channel leaves
  ambiguous.
- This can improve any downstream predictor, including a strong general model, because model capacity
  cannot reconstruct independent physical information that was never measured.
- Paired sensor outputs, independently established subsurface truth, and measured model discrepancy
  can turn those observables into a reusable prediction and evaluation oracle.
- Prospective audits can compound the asset by recording where predictions succeed, fail, or remain
  unresolved.
- The defensible asset is the calibrated dataset, acquisition operation, interpretation knowledge,
  prospective evidence, and commercial rights—not the public equations or synthetic sweep.

No comparison with a state-of-the-art external predictor has been run. Such a claim requires named
baselines and a prospectively sealed field dataset with matched inputs, budgets, and calibration
scoring.

Generated results remain gitignored by repository policy.

## Required calibration data

A field-calibrated predictor requires:

- the measured observable: acceleration, component, gradient, or tensor;
- transfer calibration from raw sensor output to SI units;
- noise spectrum, Allan deviation, bandwidth, filtering, timestamps, and settling time;
- drift, scale, relocation, tilt, vibration, magnetic, temperature, and pressure response;
- independently characterized targets and matched controls;
- independent deployments, raw outputs, corrections, exclusions, and failed acquisitions;
- conventional measurements for comparison;
- rights to use measurements, derived parameters, simulations, and trained models.

Until these exist, the software produces conditional synthetic results—not field detection claims,
certified non-detection, or a reusable calibrated predictor.

See the [instrument contract](docs/instrument-input-contract.md),
[calibration pilot](docs/calibration-pilot.md), [public-data contract](docs/public-data-contract.md),
[synthetic study contract](docs/synthetic-study-contract.md), and
[UCC meeting brief](docs/ucc-meeting-brief.md).

## Run

Development uses CPython 3.13 and supports versions 3.13 through 3.15.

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

uv run ailtir-qs observable-value-study \
  --code-identity "$(git rev-parse HEAD)"
```

Scientific commands require a clean Git checkout and bind outputs to its revision.

## Repository

```text
src/ailtir_qs/       Physics, inference, studies, and reporting
docs/                Scientific and calibration contracts
tests/               Behaviour and numerical-conformance tests
.github/workflows/   CI, package, and container gates
```

No UCC partnership or achieved instrument performance is claimed.
