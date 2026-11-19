# Instrument input contract

The forward physics cannot become an instrument-calibrated oracle until the following quantities
are known. “Unknown” is a valid state; an uncited numeric placeholder is not.

## Architecture

- Gravimeter, gravity gradiometer, or both.
- Scalar acceleration, vector component, gradient component, or tensor observable.
- Number and separation of proof masses or sensing elements.
- Proof-mass material, geometry, levitation configuration, and operating temperature.
- SQUID pickup geometry, coupling, feedback mode, and calibrated displacement-to-output transfer.
- Whether measurements are stationary, stop-and-measure, or continuous while moving.

## Metrology

- Achieved sensitivity or amplitude spectral density as a function of frequency.
- Bandwidth, sampling cadence, anti-alias filtering, and raw timestamps.
- Bias, scale factor, linearity, dynamic range, saturation, and calibration uncertainty.
- Short- and long-term drift and repeatability.
- Tilt, heading, acceleration, vibration, magnetic-field, temperature, and pressure response.
- Settling and integration time after relocation.
- Common-mode rejection if a differential or gradiometer configuration is used.

## Field operation

- Cryogen and helium-recycling requirements, hold time, cooldown, and duty cycle.
- Mass, dimensions, power, deployment time, operator requirements, and environmental limits.
- Position, elevation, orientation, and timing instrumentation with their uncertainties.
- Raw and processed output formats and the complete processing chain.

## Calibration evidence

- Calibration standards and traceability.
- Repeated measurements at known reference sites.
- Raw measurements over targets with independently established geometry and density.
- Conventional gravimeter or gradiometer measurements collected as a comparator.
- Rejected acquisitions, failure modes, maintenance events, and configuration changes.

## Data and rights

- Which existing and future measurements can be used for model development, benchmarking,
  commercial inference, and prospective evaluation.
- Background and foreground IP ownership.
- Publication, sublicensing, exclusivity, territory, application-field, and retention terms.
- Whether derived parameters, synthetic corpora, trained surrogates, and audit results can be used
  across customers.
