from __future__ import annotations

from typing import cast

import pytest

from ailtir_qs.physics import ObservationPoint, PointAnomalousMass
from ailtir_qs.studies.observable_acquisition import (
    ObservableRequest,
    SyntheticObservableOutcome,
    observable_response,
    split_maximum_north_spatial_families,
)
from ailtir_qs.studies.observable_value import (
    ObservableName,
    ObservableUnit,
    ScalarObservableSpec,
)


def _outcome(request: ObservableRequest) -> SyntheticObservableOutcome:
    return SyntheticObservableOutcome(request, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_spatial_holdout_seals_every_channel_height_and_repeat() -> None:
    rows: list[SyntheticObservableOutcome] = []
    family_index = 0
    for north in (0.0, 5.0):
        for east in (-5.0, 0.0):
            for observable in (
                ScalarObservableSpec("g_d", "m/s^2", 0.0),
                ScalarObservableSpec("t_dd", "1/s^2", 0.0),
                ScalarObservableSpec("g_d", "m/s^2", -1.0),
            ):
                for repeat in (0, 1):
                    rows.append(
                        _outcome(
                            ObservableRequest(
                                family_index,
                                ObservationPoint(east, north, observable.observation_down_m),
                                observable,
                                0,
                                repeat,
                            )
                        )
                    )
            family_index += 1

    training, held_out = split_maximum_north_spatial_families(tuple(rows))

    assert {row.request.point.north_m for row in training} == {0.0}
    assert {row.request.point.north_m for row in held_out} == {5.0}
    assert {row.request.observable.name for row in held_out} == {"g_d", "t_dd"}
    assert {row.request.point.down_m for row in held_out} == {0.0, -1.0}


def test_observable_response_maps_components_and_units_without_exchange() -> None:
    target = PointAnomalousMass(3.0, -2.0, 10.0, -70_000.0)
    point = ObservationPoint(0.0, 0.0)
    responses: dict[str, float] = {}
    for name, unit in (
        ("g_e", "m/s^2"),
        ("g_n", "m/s^2"),
        ("g_d", "m/s^2"),
        ("t_ed", "1/s^2"),
        ("t_nd", "1/s^2"),
        ("t_dd", "1/s^2"),
    ):
        spec = ScalarObservableSpec(cast(ObservableName, name), cast(ObservableUnit, unit), 0.0)
        request = ObservableRequest(0, point, spec, 0, 0)
        responses[name] = observable_response(target, request)
        assert observable_response(None, request) == 0.0

    assert responses["g_e"] < 0.0
    assert responses["g_n"] > 0.0
    assert responses["g_d"] < 0.0
    assert responses["t_ed"] < 0.0
    assert responses["t_nd"] > 0.0
    assert responses["t_dd"] < 0.0


def test_acquisition_contract_refuses_plane_mismatch_and_nonfinite_values() -> None:
    spec = ScalarObservableSpec("g_d", "m/s^2", -1.0)
    with pytest.raises(ValueError, match="plane"):
        ObservableRequest(0, ObservationPoint(0.0, 0.0, 0.0), spec, 0, 0)

    request = ObservableRequest(0, ObservationPoint(0.0, 0.0, -1.0), spec, 0, 0)
    with pytest.raises(ValueError, match="finite"):
        SyntheticObservableOutcome(request, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
