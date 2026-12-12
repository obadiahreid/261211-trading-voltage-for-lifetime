"""Static parity tests for the Igor Pro translation."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kopcha_pec import KopchaPECParameters  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
IGOR_SOURCE = ROOT / "Igor" / "KopchaPEC.ipf"
LANDMARKS = ROOT / "Igor" / "kopcha_python_landmarks.json"


def _igor_assignment(source: str, label: str) -> float:
    """Extract one labeled Igor parameter assignment.

    Args:
        source: Complete Igor procedure text.
        label: Igor dimension label used for the parameter.

    Returns:
        Numeric parameter value assigned in the Igor source.
    """

    match = re.search(
        rf"parameters\[%{re.escape(label)}\]\s*=\s*([0-9.eE+-]+)",
        source,
    )
    if match is None:
        raise AssertionError(f"missing Igor parameter assignment: {label}")
    return float(match.group(1))


def test_igor_defaults_match_python_parameters() -> None:
    """Verify every translated Igor default against the Python dataclass.

    Args:
        None.

    Returns:
        None.
    """

    source = IGOR_SOURCE.read_text(encoding="utf-8")
    parameters = KopchaPECParameters()
    expected = {
        "generationRateCm3S": parameters.generation_rate_cm3_s,
        "recombinationCm3S": parameters.recombination_cm3_s,
        "mobilityCm2VS": parameters.mobility_cm2_v_s,
        "temperatureK": parameters.temperature_k,
        "builtInVoltageV": parameters.built_in_voltage_v,
        "exchangeCurrentACm2": parameters.exchange_current_a_cm2,
        "tafelInverseV": parameters.tafel_inverse_v,
        "donorOxidationV": parameters.donor_oxidation_v,
        "bhjReductionV": parameters.bhj_reduction_v,
        "hydrogenReductionV": parameters.hydrogen_reduction_v,
        "singletEnergyEV": parameters.singlet_energy_ev,
        "radiativeScale": parameters.radiative_scale,
        "referenceVocV": parameters.reference_open_circuit_voltage_v,
        "incidentPowerWCm2": parameters.incident_power_w_cm2,
        "simulationTimeS": parameters.simulation_time_s,
        "bhjThicknessNm": parameters.bhj_thickness_nm,
        "etlThicknessNm": parameters.etl_thickness_nm,
    }

    for label, expected_value in expected.items():
        assert _igor_assignment(source, label) == expected_value


def test_igor_integrate_ode_tolerance_scales_with_generation() -> None:
    """Verify Igor's solver-specific `/E` scale is proportional to generation.

    Igor Pro's ``IntegrateODE /E`` value is not equivalent to SciPy's
    state-space absolute tolerance. For this model it must be approximately
    ``1e-6`` of the volumetric generation rate, in the practical range
    ``1e15`` to ``1e16``.

    Args:
        None.

    Returns:
        None.
    """

    source = IGOR_SOURCE.read_text(encoding="utf-8")
    generation_rate = _igor_assignment(source, "generationRateCm3S")
    tolerance = _igor_assignment(source, "absoluteToleranceCm3")

    assert 1.0e15 <= tolerance <= 1.0e16
    assert 5.0e-7 <= tolerance / generation_rate <= 2.0e-6


def test_igor_landmark_fixture_matches_current_python_output() -> None:
    """Verify the Igor landmark fixture against the current reproduction.

    Args:
        None.

    Returns:
        None.
    """

    fixture = json.loads(LANDMARKS.read_text(encoding="utf-8"))
    metrics = json.loads(
        (ROOT / "output" / "kopcha_figure1_bcd_metrics.json").read_text(
            encoding="utf-8"
        )
    )

    assert fixture["geometry_nm"] == {"bhj": 131.0, "etl": 98.0}
    assert fixture["voltage_points"] == 161
    assert fixture["offset_points"] == 21
    assert (
        fixture["zero_offset_current_ma_cm2"]
        == metrics["current_at_zero_ma_cm2"][0]
    )
    assert fixture["peak_current"] == metrics["peak_current"]
    assert fixture["peak_efficiency"] == metrics["peak_efficiency"]
