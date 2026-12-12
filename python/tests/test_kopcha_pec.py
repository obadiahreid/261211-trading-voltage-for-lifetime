"""Tests for the Kopcha et al. detailed-balance PEC reconstruction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kopcha_pec import (  # noqa: E402
    KopchaPECParameters,
    dark_generation_rate_cm3_s,
    radiative_efficiency,
    simulate_jv,
    simulate_offset_sweep,
    thermal_voltage_v,
    transfer_rates_s,
)


def test_revised_si_generation_and_voc_radiative_factor() -> None:
    """Verify revised-SI generation and the numerator placement of phi_R.

    The revised SI reports ``G = 1.3e22 cm^-3 s^-1`` in Table S2 (PDF
    page 25), and its open-circuit expression on PDF page 23 is
    ``V_OC = V_T ln(G phi_R / G_0 + 1)``.

    Args:
        None.

    Returns:
        None.
    """

    parameters = KopchaPECParameters()
    phi_zero = float(radiative_efficiency(0.0, parameters))
    dark_generation = dark_generation_rate_cm3_s(parameters)
    expected_voc = thermal_voltage_v(parameters) * np.log1p(
        parameters.generation_rate_cm3_s * phi_zero / dark_generation
    )
    misread_voc = thermal_voltage_v(parameters) * np.log1p(
        parameters.generation_rate_cm3_s / (dark_generation * phi_zero)
    )

    assert parameters.generation_rate_cm3_s == 1.3e22
    np.testing.assert_allclose(
        expected_voc,
        parameters.reference_open_circuit_voltage_v,
        rtol=1.0e-12,
    )
    assert not np.isclose(expected_voc, misread_voc)


def test_favorable_offset_suppresses_reverse_transfer_and_emission() -> None:
    """Verify detailed-balance trends for a favorable ETL offset.

    Args:
        None.

    Returns:
        None.
    """

    parameters = KopchaPECParameters()
    voltage = np.array([0.0, 0.4], dtype=float)
    forward, reverse = transfer_rates_s(voltage, 0.1, parameters)
    expected_ratio = np.exp(-0.1 / thermal_voltage_v(parameters))

    np.testing.assert_allclose(reverse / forward, expected_ratio, rtol=1.0e-12)
    assert radiative_efficiency(0.1, parameters) < radiative_efficiency(
        0.0,
        parameters,
    )


def test_zero_offset_curve_reproduces_figure_1b_landmarks() -> None:
    """Check the zero-offset current and high-bias roll-off in Figure 1b.

    Args:
        None.

    Returns:
        None.
    """

    result = simulate_jv(
        np.array([0.0, 0.4, 0.8], dtype=float),
        0.0,
        KopchaPECParameters(),
    )

    assert 6.4 < result.current_a_cm2[0] * 1.0e3 < 6.8
    assert 2.0 < result.current_a_cm2[1] * 1.0e3 < 3.5
    assert abs(result.current_a_cm2[2] * 1.0e3) < 0.15
    assert result.relative_rhs_residual < 5.0e-3


def test_offset_sweep_reproduces_figure_1c_peak() -> None:
    """Check the current and efficiency peaks digitized from Figure 1c.

    Args:
        None.

    Returns:
        None.
    """

    offsets = np.array([0.0, 0.05, 0.1, 0.2, 0.3], dtype=float)
    voltage = np.linspace(0.0, 0.8, 81)
    result = simulate_offset_sweep(offsets, voltage, KopchaPECParameters())
    peak_current_index = int(np.argmax(result.current_at_zero_a_cm2))
    peak_efficiency_index = int(
        np.argmax(result.power_conversion_efficiency_percent)
    )

    assert offsets[peak_current_index] == 0.1
    assert 10.4 < result.current_at_zero_a_cm2[peak_current_index] * 1.0e3 < 11.0
    assert offsets[peak_efficiency_index] == 0.05
    assert 1.5 < result.power_conversion_efficiency_percent[
        peak_efficiency_index
    ] < 1.8
