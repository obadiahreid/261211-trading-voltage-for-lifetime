"""Kopcha et al. detailed-balance photocathode model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import solve_ivp
from scipy.sparse import kron
from scipy.sparse import eye as sparse_eye
from scipy.sparse import csr_matrix

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class KopchaPECParameters:
    """Store reported and inferred parameters for the PEC device model."""

    generation_rate_cm3_s: float = 1.3e22
    recombination_cm3_s: float = 5.5e-11
    mobility_cm2_v_s: float = 5.0e-5
    temperature_k: float = 300.0
    built_in_voltage_v: float = 0.8328
    exchange_current_a_cm2: float = 8.7e-5
    tafel_inverse_v: float = 19.2
    donor_oxidation_v: float = 5.42
    bhj_reduction_v: float = 4.05
    hydrogen_reduction_v: float = 4.38
    singlet_energy_ev: float = 1.55
    radiative_scale: float = 1.0e-5
    reference_open_circuit_voltage_v: float = 0.8
    incident_power_w_cm2: float = 0.1
    simulation_time_s: float = 200.0e-6
    bhj_thickness_nm: float = 131.0
    etl_thickness_nm: float = 98.0
    relative_tolerance: float = 2.0e-7
    absolute_tolerance_cm3: float = 1.0e3


@dataclass(frozen=True)
class JVResult:
    """Store one simulated current-voltage curve and its state variables."""

    voltage_v: FloatArray
    current_a_cm2: FloatArray
    photocurrent_a_cm2: FloatArray
    hole_density_cm3: FloatArray
    bhj_electron_density_cm3: FloatArray
    etl_electron_density_cm3: FloatArray
    extracted_flux_cm2_s: FloatArray
    open_circuit_voltage_v: float
    radiative_efficiency: float
    relative_rhs_residual: float


@dataclass(frozen=True)
class OffsetSweepResult:
    """Store PEC outputs evaluated over reduction-energy offsets."""

    delta_g_red_v: FloatArray
    voltage_v: FloatArray
    current_a_cm2: FloatArray
    photocurrent_a_cm2: FloatArray
    current_at_zero_a_cm2: FloatArray
    power_conversion_efficiency_percent: FloatArray
    open_circuit_voltage_v: FloatArray
    relative_rhs_residual: FloatArray


def thermal_voltage_v(parameters: KopchaPECParameters) -> float:
    """Calculate the thermal voltage, which equals $k_B T/q$.

    Args:
        parameters: Model parameters containing the absolute temperature.

    Returns:
        Thermal voltage in volts.
    """

    return Boltzmann * parameters.temperature_k / elementary_charge


def etl_reduction_potential_v(
    delta_g_red_v: float | FloatArray,
    parameters: KopchaPECParameters,
) -> float | FloatArray:
    """Convert the plotted favorable offset magnitude to the ETL potential.

    Args:
        delta_g_red_v: Nonnegative magnitude of favorable BHJ-to-ETL transfer
            in electron-volts per elementary charge, numerically equal to volts.
        parameters: Model parameters containing the BHJ reduction potential.

    Returns:
        ETL reduction potential versus vacuum in volts.
    """

    offset = np.asarray(delta_g_red_v, dtype=float)
    if np.any(offset < 0.0):
        raise ValueError("delta_g_red_v must be a nonnegative offset magnitude")
    result = parameters.bhj_reduction_v + offset
    return float(result) if result.ndim == 0 else result


def radiative_efficiency(
    delta_g_red_v: float | FloatArray,
    parameters: KopchaPECParameters,
) -> float | FloatArray:
    """Calculate the empirically scaled external radiative efficiency.

    Args:
        delta_g_red_v: Nonnegative favorable transfer magnitude in volts.
        parameters: Model parameters defining the S1 and redox energies.

    Returns:
        Dimensionless external radiative efficiency.
    """

    etl_reduction = np.asarray(
        etl_reduction_potential_v(delta_g_red_v, parameters),
        dtype=float,
    )
    charge_separated_energy_ev = (
        parameters.donor_oxidation_v - etl_reduction
    )
    delta_g_cs_to_s1_ev = charge_separated_energy_ev - parameters.singlet_energy_ev
    equilibrium_ratio = np.exp(delta_g_cs_to_s1_ev / thermal_voltage_v(parameters))
    efficiency = parameters.radiative_scale * equilibrium_ratio / (
        1.0 + equilibrium_ratio
    )
    return float(efficiency) if efficiency.ndim == 0 else efficiency


def dark_generation_rate_cm3_s(parameters: KopchaPECParameters) -> float:
    """Recover the calibrated 300 K blackbody generation rate.

    The source does not report the absorptance spectrum used for its blackbody
    overlap. It does state that the radiative scale was chosen to give a
    0.8 V open-circuit voltage at zero ETL offset. This relation uniquely
    recovers the generation rate needed by the published equations.

    Args:
        parameters: Model parameters containing the generation rate and the
            reported zero-offset open-circuit-voltage calibration.

    Returns:
        Calibrated blackbody generation rate in cm^-3 s^-1.
    """

    phi_zero = float(radiative_efficiency(0.0, parameters))
    exponent = np.expm1(
        parameters.reference_open_circuit_voltage_v
        / thermal_voltage_v(parameters)
    )
    return parameters.generation_rate_cm3_s * phi_zero / exponent


def extraction_rates_s(
    voltage_v: FloatArray,
    parameters: KopchaPECParameters,
) -> tuple[FloatArray, FloatArray]:
    """Calculate voltage-dependent BHJ and ETL extraction rates.

    Args:
        voltage_v: One-dimensional applied-potential array in volts.
        parameters: Model parameters containing mobility and layer geometry.

    Returns:
        Tuple containing BHJ and ETL extraction rates in s^-1.
    """

    voltage = np.asarray(voltage_v, dtype=float)
    if voltage.ndim != 1 or voltage.size == 0:
        raise ValueError("voltage_v must be a nonempty one-dimensional array")
    bhj_length_cm = parameters.bhj_thickness_nm * 1.0e-7
    etl_length_cm = parameters.etl_thickness_nm * 1.0e-7
    total_length_cm = bhj_length_cm + etl_length_cm
    diffusion_prefactor = parameters.mobility_cm2_v_s * thermal_voltage_v(parameters)
    drift = parameters.mobility_cm2_v_s * (
        voltage - parameters.built_in_voltage_v
    )
    bhj_rate = (
        diffusion_prefactor / (6.0 * bhj_length_cm**2)
        - drift / (total_length_cm * bhj_length_cm)
    )
    etl_rate = (
        diffusion_prefactor / (6.0 * etl_length_cm**2)
        - drift / (total_length_cm * etl_length_cm)
    )
    if np.any(bhj_rate < 0.0) or np.any(etl_rate < 0.0):
        raise ValueError("applied voltage produces an unphysical negative extraction rate")
    return bhj_rate, etl_rate


def transfer_rates_s(
    voltage_v: FloatArray,
    delta_g_red_v: float,
    parameters: KopchaPECParameters,
) -> tuple[FloatArray, FloatArray]:
    """Calculate contacted-device forward and reverse transfer rates.

    The SSMC fitting model contains only the diffusion term because that
    experiment has no contacts or applied device voltage. The PEC device has
    contacts, built-in field, and applied bias, so its forward ETL transport
    uses the full ETL drift-diffusion rate.

    Args:
        voltage_v: One-dimensional applied-potential array in volts.
        delta_g_red_v: Nonnegative magnitude of favorable ETL transfer in volts.
        parameters: Model parameters containing transport properties.

    Returns:
        Tuple containing BHJ-to-ETL and ETL-to-BHJ rates in s^-1.
    """

    _, etl_extraction_rate = extraction_rates_s(voltage_v, parameters)
    forward_rate = etl_extraction_rate
    reverse_rate = forward_rate * np.exp(
        -delta_g_red_v / thermal_voltage_v(parameters)
    )
    return forward_rate, reverse_rate


def _population_rhs(
    _time_s: float,
    state_flat: FloatArray,
    bhj_extraction_s: FloatArray,
    etl_extraction_s: FloatArray,
    forward_transfer_s: FloatArray,
    reverse_transfer_s: FloatArray,
    parameters: KopchaPECParameters,
) -> FloatArray:
    """Evaluate the coupled BHJ/ETL population equations.

    Args:
        _time_s: Integration time in seconds; the autonomous model does not use it.
        state_flat: Flattened ``(N, 3)`` array of carrier densities in cm^-3.
        bhj_extraction_s: BHJ extraction rates for N voltages in s^-1.
        etl_extraction_s: ETL extraction rates for N voltages in s^-1.
        forward_transfer_s: BHJ-to-ETL transfer rates in s^-1.
        reverse_transfer_s: ETL-to-BHJ transfer rates in s^-1.
        parameters: Model parameters defining generation and recombination.

    Returns:
        Flattened density derivatives in cm^-3 s^-1.
    """

    state = state_flat.reshape((-1, 3))
    hole, bhj_electron, etl_electron = np.maximum(state, 0.0).T
    extraction = np.minimum(
        bhj_extraction_s * hole,
        etl_extraction_s * etl_electron,
    )
    recombination = (
        parameters.recombination_cm3_s * hole * bhj_electron
    )
    hole_derivative = parameters.generation_rate_cm3_s - recombination - extraction
    bhj_derivative = (
        parameters.generation_rate_cm3_s
        - recombination
        - forward_transfer_s * bhj_electron
        + reverse_transfer_s * etl_electron
    )
    etl_derivative = (
        forward_transfer_s * bhj_electron
        - reverse_transfer_s * etl_electron
        - extraction
    )
    return np.column_stack(
        (hole_derivative, bhj_derivative, etl_derivative)
    ).ravel()


def solve_populations(
    voltage_v: FloatArray,
    delta_g_red_v: float,
    parameters: KopchaPECParameters,
) -> tuple[FloatArray, float]:
    """Integrate all voltage points to the reported 200 microsecond endpoint.

    Args:
        voltage_v: One-dimensional applied-potential array in volts.
        delta_g_red_v: Nonnegative magnitude of favorable ETL transfer in volts.
        parameters: Model parameters including integration tolerances.

    Returns:
        Tuple of the ``(N, 3)`` final carrier-density array in cm^-3 and the
        largest derivative magnitude normalized by the generation rate.
    """

    voltage = np.asarray(voltage_v, dtype=float)
    bhj_extraction, etl_extraction = extraction_rates_s(voltage, parameters)
    forward_transfer, reverse_transfer = transfer_rates_s(
        voltage,
        delta_g_red_v,
        parameters,
    )
    number_of_biases = voltage.size
    local_block = csr_matrix(np.ones((3, 3), dtype=bool))
    jacobian_sparsity = kron(
        sparse_eye(number_of_biases, format="csr"),
        local_block,
        format="csr",
    )
    initial_state = np.zeros(3 * number_of_biases, dtype=float)
    rhs_args = (
        bhj_extraction,
        etl_extraction,
        forward_transfer,
        reverse_transfer,
        parameters,
    )
    solution = solve_ivp(
        _population_rhs,
        (0.0, parameters.simulation_time_s),
        initial_state,
        args=rhs_args,
        method="BDF",
        rtol=parameters.relative_tolerance,
        atol=parameters.absolute_tolerance_cm3,
        jac_sparsity=jacobian_sparsity,
    )
    if not solution.success:
        raise RuntimeError(f"carrier-population integration failed: {solution.message}")
    final_state = np.maximum(solution.y[:, -1].reshape((-1, 3)), 0.0)
    final_rhs = _population_rhs(
        parameters.simulation_time_s,
        final_state.ravel(),
        *rhs_args,
    )
    relative_residual = float(
        np.max(np.abs(final_rhs)) / parameters.generation_rate_cm3_s
    )
    return final_state, relative_residual


def simulate_jv(
    voltage_v: FloatArray,
    delta_g_red_v: float,
    parameters: KopchaPECParameters | None = None,
) -> JVResult:
    """Simulate one Kopcha et al. PEC current-voltage curve.

    Args:
        voltage_v: One-dimensional applied-potential array in volts.
        delta_g_red_v: Nonnegative favorable-transfer magnitude in volts.
        parameters: Optional model parameters; defaults reproduce Figure 1.

    Returns:
        Current-voltage result with carrier populations and diagnostics.
    """

    model = parameters or KopchaPECParameters()
    voltage = np.asarray(voltage_v, dtype=float)
    populations, relative_residual = solve_populations(
        voltage,
        delta_g_red_v,
        model,
    )
    hole, bhj_electron, etl_electron = populations.T
    bhj_extraction, etl_extraction = extraction_rates_s(voltage, model)
    extracted_volume_rate = np.minimum(
        bhj_extraction * hole,
        etl_extraction * etl_electron,
    )
    total_length_cm = (
        model.bhj_thickness_nm + model.etl_thickness_nm
    ) * 1.0e-7
    extracted_flux = extracted_volume_rate * total_length_cm
    phi_r = float(radiative_efficiency(delta_g_red_v, model))
    thermal_voltage = thermal_voltage_v(model)
    dark_generation = dark_generation_rate_cm3_s(model)
    radiative_loss = (
        dark_generation
        * total_length_cm
        / phi_r
        * np.expm1(voltage / thermal_voltage)
    )
    photocurrent = (extracted_flux - radiative_loss) * elementary_charge
    open_circuit_voltage = thermal_voltage * np.log1p(
        model.generation_rate_cm3_s / dark_generation * phi_r
    )
    etl_reduction = float(etl_reduction_potential_v(delta_g_red_v, model))
    overpotential = (
        (model.donor_oxidation_v + etl_reduction) / 2.0
        - model.hydrogen_reduction_v
        - open_circuit_voltage
        + voltage
    )
    logistic_denominator = 1.0 + np.exp(
        -model.tafel_inverse_v * overpotential
    )
    current = photocurrent + (
        model.exchange_current_a_cm2 - photocurrent
    ) / logistic_denominator
    return JVResult(
        voltage_v=voltage,
        current_a_cm2=current,
        photocurrent_a_cm2=photocurrent,
        hole_density_cm3=hole,
        bhj_electron_density_cm3=bhj_electron,
        etl_electron_density_cm3=etl_electron,
        extracted_flux_cm2_s=extracted_flux,
        open_circuit_voltage_v=float(open_circuit_voltage),
        radiative_efficiency=phi_r,
        relative_rhs_residual=relative_residual,
    )


def power_conversion_efficiency_percent(
    result: JVResult,
    parameters: KopchaPECParameters,
) -> float:
    """Calculate the maximum simulated power as a percent of incident power.

    Args:
        result: Simulated PEC current-voltage curve.
        parameters: Model parameters containing the incident optical power.

    Returns:
        Maximum power-conversion efficiency in percent.
    """

    power_density_w_cm2 = result.current_a_cm2 * result.voltage_v
    return float(
        100.0
        * np.max(power_density_w_cm2)
        / parameters.incident_power_w_cm2
    )


def simulate_offset_sweep(
    delta_g_red_v: FloatArray,
    voltage_v: FloatArray,
    parameters: KopchaPECParameters | None = None,
) -> OffsetSweepResult:
    """Simulate Figure 1 outputs over ETL reduction-energy offsets.

    Args:
        delta_g_red_v: One-dimensional favorable-transfer magnitudes in volts.
        voltage_v: One-dimensional applied-potential grid in volts.
        parameters: Optional model parameters; defaults reproduce Figure 1.

    Returns:
        Offset-sweep currents, efficiencies, voltages, and residual diagnostics.
    """

    model = parameters or KopchaPECParameters()
    offsets = np.asarray(delta_g_red_v, dtype=float)
    voltage = np.asarray(voltage_v, dtype=float)
    if offsets.ndim != 1 or offsets.size == 0:
        raise ValueError("delta_g_red_v must be a nonempty one-dimensional array")
    current = np.empty((offsets.size, voltage.size), dtype=float)
    photocurrent = np.empty_like(current)
    current_at_zero = np.empty(offsets.size, dtype=float)
    efficiency = np.empty(offsets.size, dtype=float)
    open_circuit_voltage = np.empty(offsets.size, dtype=float)
    residual = np.empty(offsets.size, dtype=float)
    zero_index = int(np.argmin(np.abs(voltage)))

    # Each solve vectorizes all voltages; the short outer loop changes thermodynamics.
    for index, offset in enumerate(offsets):
        result = simulate_jv(voltage, float(offset), model)
        current[index] = result.current_a_cm2
        photocurrent[index] = result.photocurrent_a_cm2
        current_at_zero[index] = result.current_a_cm2[zero_index]
        efficiency[index] = power_conversion_efficiency_percent(result, model)
        open_circuit_voltage[index] = result.open_circuit_voltage_v
        residual[index] = result.relative_rhs_residual

    return OffsetSweepResult(
        delta_g_red_v=offsets,
        voltage_v=voltage,
        current_a_cm2=current,
        photocurrent_a_cm2=photocurrent,
        current_at_zero_a_cm2=current_at_zero,
        power_conversion_efficiency_percent=efficiency,
        open_circuit_voltage_v=open_circuit_voltage,
        relative_rhs_residual=residual,
    )
