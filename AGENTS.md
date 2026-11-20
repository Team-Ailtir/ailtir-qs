# Ailtir QS agent contract

## Purpose

This repository builds an experimentally calibrated, uncertainty-aware platform for gravity surveys
made with quantum sensors. It connects subsurface target hypotheses to gravity observations,
instrument response, inversion, survey design, and eventually prospective decisions.

## Repository state

- The tracked repository represents the current intended system, not a diary of its evolution.
- Plans and private meeting notes live in ignored `workbench/` paths.
- Local data and generated results live in ignored `data/`, `outputs/`, and `artifacts/` paths.
- Never commit secrets, unpublished partner information, proprietary survey data, generated model
  weights, or large downloaded datasets.
- Preserve user changes and keep unrelated modifications out of the current change.

## Python toolchain

- Use CPython 3.13 for development; support Python 3.13 through 3.15.
- Use uv for Python, dependencies, environments, locking, and builds.
- Use a `src/` layout and absolute imports.
- Type public boundaries; mypy runs in strict mode.
- Ruff is the only formatter and linter.
- Pytest tests public scientific behavior and distinct failure classes.
- Use SI units internally. Domain units may appear only in explicit, tested boundary adapters.

## Scientific integrity

- Keep subsurface geometry, density model, Newtonian forward physics, instrument response,
  environmental corrections, inversion, and customer decision as separately testable layers.
- Distinguish measured, calculated, fitted, assumed, inherited, and target specifications.
- Do not promote a project target, simulated sensitivity, or publicity statement to achieved
  instrument performance.
- Never treat magnetic, electromagnetic, radiometric, geological, or terrain data as gravity
  measurements. They may enter only as declared priors, covariates, or comparator observations.
- Preserve whether an observable is gravitational acceleration, a vector component, a spatial
  gradient, or a tensor component. Never silently exchange them.
- Every scientific parameter carries units, coordinate frame, conditions, provenance, and
  uncertainty where available.
- Never replace an unreported instrument or site condition with a numeric placeholder. Synthetic
  assumptions must have a separate identity and be swept rather than presented as facts.
- Never treat a synthetic truth, posterior mode, or best fit as field ground truth.
- A public known site is retrospective evidence, not prospective evaluation.
- Report non-identifiability and model discrepancy explicitly. A narrow posterior under an
  incomplete model is not calibrated certainty.
- For exterior observations of a uniform sphere, infer anomalous mass rather than separately
  claiming radius and density contrast unless an independent observation constrains one of them.
- Preserve independent deployments, field points, and technical repeats as distinct identities.
  Technical repeats do not create independent site or target evidence.
- Withhold complete spatial acquisition families across every deployment and repeat. Prediction
  requests must not carry held-out outcomes into fitting or prediction.
- A model-discrepancy truth family cannot inherit parameter-coverage claims from the fitted family.
  In particular, an infinite cylinder has line mass, not a finite total anomalous mass.
- A detection envelope is conditional on instrument, environment, survey geometry, target class,
  and noise assumptions. It is not a field guarantee or certified exclusion.
- Do not train or advertise a predictor until paired measurements and independently established
  target truth exist. A surrogate trained on simulations learns the simulator.
- Do not build an RL environment until its oracle, action space, reward, audit path, and shortcut
  tests are defined. Optimizing an uncalibrated simulator is not field intelligence.

## Engineering and provenance

- Keep domain logic independent of notebooks, CLIs, storage, and external APIs.
- Validate external inputs at ingestion boundaries and fail on missing units, coordinate systems,
  identities, or provenance.
- Make randomness explicit and seedable.
- Record data, code, model, configuration, and instrument-contract versions for generated results.
- Content-address generated scientific bundles and keep concrete results ignored.
- Prefer primary sources and exact source locations. Mark preprints and unresolved conflicts.
- Do not add abstractions or dependencies without a current caller.
- Use `rg` for search and `apply_patch` for manual edits.
- Never weaken a quality gate to make CI green.

## Security and documentation

- Pin GitHub Actions by full commit SHA and use least-privilege permissions.
- Containers run as a non-root user and contain runtime requirements only.
- Documentation describes current verified behavior and does not claim partnerships, benchmarks,
  rights, instrument capabilities, or scientific results that have not been established.

## Canonical commands

```sh
uv sync --locked --all-groups
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
uv run pyproject-fmt --check pyproject.toml
uv run mdformat --check AGENTS.md README.md CONTRIBUTING.md SECURITY.md docs/*.md
uv run yamllint .github .pre-commit-config.yaml
uv run pip-audit
uv build
docker build --tag ailtir-qs:local .
docker run --rm ailtir-qs:local --version
```
