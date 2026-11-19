# Public data contract

Public Irish data can establish terrain, geological context, known-feature candidates, and weak
priors. No identified public dataset supplies all three elements required to calibrate a gravimeter:
independently surveyed three-dimensional target geometry, material and water state, and coincident
gravity observations.

## Ranked sources

| Priority | Source | Intended role | Calibration boundary |
| --- | --- | --- | --- |
| 1 | [GSI Open Topographic LiDAR](https://data.gov.ie/dataset/open-topographic-lidar-data/resource/7ae7af0e-c975-4834-ae3b-96d988fb8372) | Terrain correction, station elevation, survey design | Elevation is not gravity or subsurface truth. Bind the exact tile, provider, DTM/DSM type, cell size, date, vertical datum, and licence. |
| 2 | [GSI National Karst Landform Database](https://data.gov.ie/dataset/groundwater-karst-data-ireland-roini-itm) | Candidate-site registry and weak geometry prior | Feature centres and nominal dimensions are not surveyed 3D geometry, density, water state, or gravity. The registry is incomplete. |
| 3 | [GSI Geotechnical Site Investigations](https://data.gov.ie/dataset/geotechnical-site-investigations-ireland-roi-itm) | Stratigraphy, groundwater, construction history, candidate known targets | A catalog licence does not automatically establish rights to every linked third-party report. A report becomes target evidence only after member-level authentication. |
| 4 | [GSI Verified Bedrock Boreholes](https://data.gov.ie/dataset/bedrock-boreholes-150000-ireland-roi-itm) | Pointwise depth and lithology constraint | A borehole is not complete geometry or a density measurement. |
| 5 | [GSI Bedrock Geology](https://data.gov.ie/en_GB/dataset/bedrock-geology-150000-ireland-roi-itm-incomplete) and [Quaternary Sediments](https://data.gov.ie/dataset/quaternary-sediments-150000-ireland-roi-itm) | Background-model structure and geological prior | Lithology must not be silently converted into a fixed density; use sourced density distributions and uncertainty. |
| 6 | [GSI Groundwater Wells and Springs](https://data.gov.ie/dataset/groundwater-wells-and-springs-ireland-roi-itm) | Water-state and overburden nuisance prior | Incomplete, variably located, and not a time-matched groundwater series. |
| 7 | [UBSS County Clare cave surveys](https://ubss.org.uk/research/cave_surveys/clare/) | Potential high-detail internal geometry test case | CC BY-NC-SA 4.0 is not commercial reuse permission. Geometry still lacks coincident gravity and material state. Obtain permission before commercial use. |
| 8 | [EPA mine-site features](https://data.gov.ie/dataset/mine-site-features) | Candidate shaft and mine registry | Surface features do not establish underground 3D void geometry. |
| 9 | [Tellus airborne geophysics](https://www.gsi.ie/data-and-maps/geophysics/) | Regional magnetic, EM, and radiometric covariates | Wrong observable for gravimeter calibration. Never present it as gravity evidence. |

## Gravity references

UCC's Crawford Observatory is reported as an International Gravity Station Network location. Exact
monument reoccupation with a traceable value, epoch, uncertainty, reference height, vertical
gradient, and contemporaneous tide, pressure, and hydrology corrections could test absolute scale.
It would not validate sensitivity, drift, field robustness, or cavity-detection performance.

No authenticated, openly reusable Irish terrestrial gravity package was found in the official GSI
and Data.gov.ie catalog search. This means “not found,” not “does not exist.” Any BGI, petroleum, or
other gravity data requires record-level resolution and commercial-rights verification.

## Acquisition manifest fields

Every acquired member must record:

- Source identifier, exact resource/member URL, content hash, retrieval time, and publisher.
- Exact licence member, licence URL or SPDX identifier, scope, attribution, and derivative or
  redistribution restrictions.
- Observable, units, coordinate reference system, vertical datum, spatial resolution or scale, and
  acquisition date.
- Geometry semantics and stated positional or measurement accuracy.
- One corpus role and one calibration-eligibility decision with reason.

Allowed roles are:

- `calibration_reference`: a traceable gravity reference, not target calibration.
- `target_truth`: independently surveyed 3D geometry and material state.
- `prior_or_covariate`: terrain, geology, borehole, groundwater, magnetic, or EM context.
- `candidate_site`: a registry entry requiring further verification.
- `synthetic_observation`: simulator output, never measurement evidence.
