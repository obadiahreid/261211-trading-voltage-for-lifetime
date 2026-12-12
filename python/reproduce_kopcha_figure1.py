"""Generate the Kopcha et al. Figure 1b-d reproduction."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import AutoMinorLocator
from matplotlib.transforms import Bbox

from kopcha_pec import KopchaPECParameters, OffsetSweepResult, simulate_offset_sweep

FIGURE_1B_VOLTAGE_V = np.arange(0.025, 0.8, 0.025)
FIGURE_1B_CURRENT_MA_CM2 = np.array(
    [
        4.2313,
        4.1088,
        3.9864,
        3.8639,
        3.7415,
        3.6190,
        3.4966,
        3.3605,
        3.2245,
        3.0612,
        2.9116,
        2.7211,
        2.5306,
        2.2857,
        2.0136,
        1.7007,
        1.3878,
        1.0748,
        0.7891,
        0.5714,
        0.4082,
        0.2993,
        0.2313,
        0.1905,
        0.1633,
        0.1497,
        0.1429,
        0.1361,
        0.1293,
        0.1293,
        0.1156,
    ],
    dtype=float,
)
FIGURE_1C_OFFSET_V = np.arange(0.025, 0.376, 0.025)
FIGURE_1C_CURRENT_MA_CM2 = np.array(
    [
        5.268,
        5.990,
        6.325,
        6.427,
        6.458,
        6.427,
        6.325,
        6.142,
        5.766,
        5.105,
        4.190,
        3.031,
        2.014,
        1.220,
        0.712,
    ],
    dtype=float,
)
FIGURE_1C_PCE_PERCENT = np.array(
    [
        0.943,
        1.003,
        0.970,
        0.888,
        0.778,
        0.665,
        0.544,
        0.427,
        0.320,
        0.222,
        0.147,
        0.092,
        0.062,
        0.052,
        0.052,
    ],
    dtype=float,
)


def _style_axis(axis: plt.Axes) -> None:
    """Apply the shared publication styling to one axis.

    Args:
        axis: Matplotlib axis to style.

    Returns:
        None.
    """

    axis.tick_params(which="both", direction="out", labelsize=9)
    axis.tick_params(which="major", length=4, width=0.8)
    axis.tick_params(which="minor", length=2, width=0.7)
    axis.xaxis.set_minor_locator(AutoMinorLocator())
    axis.yaxis.set_minor_locator(AutoMinorLocator())
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)


def _transition_voltage_v(result: OffsetSweepResult) -> float:
    """Locate the zero-offset current midpoint used to mark panel b.

    Args:
        result: Complete offset sweep containing the zero-offset JV curve.

    Returns:
        Applied potential at the largest-magnitude current slope in volts.
    """

    zero_offset_current = result.current_a_cm2[0]
    target_current = 0.5 * (
        zero_offset_current[0] + zero_offset_current[-1]
    )
    return float(
        result.voltage_v[np.argmin(np.abs(zero_offset_current - target_current))]
    )


def _validate_layout(
    figure: plt.Figure,
    annotation_artists: tuple[plt.Text, ...],
    annotation_trace_artists: tuple[plt.Line2D, ...],
    annotation_axis: plt.Axes,
    colorbar_axis: plt.Axes,
    data_axis: plt.Axes,
    data_trace_artists: tuple[plt.Line2D, ...],
    panel_label: plt.Text,
    adjacent_axis_labels: tuple[plt.Text, plt.Text],
) -> None:
    """Reject rendered annotations or color scales that overlap plot content.

    Args:
        figure: Fully laid-out Matplotlib figure.
        annotation_artists: Text annotations that must not cross plotted lines.
        annotation_trace_artists: Panel-b lines that annotations must avoid.
        annotation_axis: Panel-b axis whose spines annotations must clear.
        colorbar_axis: Axis containing the panel-d color scale.
        data_axis: Panel-d data axis that must contain the color scale.
        data_trace_artists: Panel-d traces that the color scale must avoid.
        panel_label: Panel-d alphabetic label that the color scale must avoid.
        adjacent_axis_labels: Neighboring panel-c and panel-d y-axis labels.

    Returns:
        None.

    Raises:
        RuntimeError: If an annotation intersects a trace or the color scale
            overlaps the data axis or panel label.
    """

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    annotation_axis_bounds = annotation_axis.get_window_extent(renderer=renderer)
    annotation_safe_bounds = Bbox.from_extents(
        annotation_axis_bounds.x0 + 8.0,
        annotation_axis_bounds.y0 + 8.0,
        annotation_axis_bounds.x1 - 8.0,
        annotation_axis_bounds.y1 - 8.0,
    )
    for annotation in annotation_artists:
        text_bounds = annotation.get_window_extent(renderer=renderer).expanded(
            1.04,
            1.10,
        )
        if not (
            text_bounds.x0 >= annotation_safe_bounds.x0
            and text_bounds.y0 >= annotation_safe_bounds.y0
            and text_bounds.x1 <= annotation_safe_bounds.x1
            and text_bounds.y1 <= annotation_safe_bounds.y1
        ):
            raise RuntimeError(
                f"annotation lacks padding from an axis spine: "
                f"{annotation.get_text()!r}"
            )
        for trace in annotation_trace_artists:
            display_path = trace.get_path().transformed(trace.get_transform())
            if display_path.intersects_bbox(text_bounds, filled=False):
                raise RuntimeError(
                    f"annotation overlaps a plotted trace: {annotation.get_text()!r}"
                )

    colorbar_bounds = colorbar_axis.get_tightbbox(renderer=renderer)
    data_axis_bounds = data_axis.get_window_extent(renderer=renderer)
    colorbar_safe_bounds = Bbox.from_extents(
        data_axis_bounds.x0 + 6.0,
        data_axis_bounds.y0 + 6.0,
        data_axis_bounds.x1 - 6.0,
        data_axis_bounds.y1 - 6.0,
    )
    if not (
        colorbar_bounds.x0 >= colorbar_safe_bounds.x0
        and colorbar_bounds.y0 >= colorbar_safe_bounds.y0
        and colorbar_bounds.x1 <= colorbar_safe_bounds.x1
        and colorbar_bounds.y1 <= colorbar_safe_bounds.y1
    ):
        raise RuntimeError(
            "panel-d color scale is not fully inside the data axis: "
            f"colorbar={colorbar_bounds.bounds}, "
            f"safe_axis={colorbar_safe_bounds.bounds}"
        )
    for trace in data_trace_artists:
        display_path = trace.get_path().transformed(trace.get_transform())
        if display_path.intersects_bbox(colorbar_bounds, filled=False):
            raise RuntimeError("panel-d color scale overlaps a plotted trace")
    if colorbar_bounds.overlaps(panel_label.get_window_extent(renderer=renderer)):
        raise RuntimeError("panel-d color scale overlaps the panel label")
    first_label_bounds = adjacent_axis_labels[0].get_window_extent(
        renderer=renderer
    )
    second_label_bounds = adjacent_axis_labels[1].get_window_extent(
        renderer=renderer
    )
    if first_label_bounds.overlaps(second_label_bounds):
        raise RuntimeError("adjacent panel y-axis labels overlap")


def create_figure(
    result: OffsetSweepResult,
    output_directory: Path,
) -> tuple[Path, Path]:
    """Create transparent PNG and PDF reproductions of Figure 1b-d.

    Args:
        result: Simulated offset sweep on the desired voltage grid.
        output_directory: Directory that will receive the exported files.

    Returns:
        Paths to the PNG and PDF exports.
    """

    output_directory.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(8.0, 3.15),
        gridspec_kw={"wspace": 0.47},
    )
    axis_b, axis_c, axis_d = axes
    panel_b_ymax = (
        np.ceil(np.max(result.current_a_cm2[0]) * 1.0e3 * 1.08 * 2.0) / 2.0
    )
    panel_c_left_ymax = (
        np.ceil(
            np.max(result.power_conversion_efficiency_percent) * 1.08 * 10.0
        )
        / 10.0
    )
    current_ymax = (
        np.ceil(np.max(result.current_at_zero_a_cm2) * 1.0e3 * 1.08 * 2.0)
        / 2.0
    )

    panel_b_trace = axis_b.plot(
        result.voltage_v,
        result.current_a_cm2[0] * 1.0e3,
        color="#9d0140",
        linewidth=1.6,
    )[0]
    transition_voltage = _transition_voltage_v(result)
    panel_b_transition = axis_b.axvline(
        transition_voltage,
        color="black",
        linestyle=(0, (3, 3)),
        linewidth=0.9,
    )
    extraction_label = axis_b.text(
        0.08,
        0.24,
        "Extraction\nlimited",
        transform=axis_b.transAxes,
    )
    butler_volmer_label = axis_b.text(
        0.94,
        0.66,
        "Butler-Volmer\nlimited",
        transform=axis_b.transAxes,
        ha="right",
    )
    axis_b.set(
        xlim=(0.0, 0.8),
        ylim=(0.0, panel_b_ymax),
        xlabel="Applied potential (V)",
        ylabel=r"$J$ (mA cm$^{-2}$)",
    )

    axis_c.plot(
        result.delta_g_red_v,
        result.power_conversion_efficiency_percent,
        color="black",
        linewidth=1.5,
    )
    axis_c.set(
        xlim=(0.0, 0.4),
        ylim=(0.0, panel_c_left_ymax),
        xlabel=r"$|\Delta G_{\mathrm{red}}|$ (V)",
        ylabel=r"PCE$_{\mathrm{PV}}$ (%)",
    )
    axis_c_right = axis_c.twinx()
    axis_c_right.plot(
        result.delta_g_red_v,
        result.current_at_zero_a_cm2 * 1.0e3,
        color="red",
        linewidth=1.5,
    )
    axis_c_right.set_ylim(0.0, current_ymax)
    axis_c_right.set_ylabel(
        r"$J_{V=0}$ (mA cm$^{-2}$)",
        color="red",
        fontsize=9,
        fontweight="bold",
        labelpad=-5,
    )
    axis_c_right.tick_params(axis="y", colors="red", labelsize=9)
    axis_c_right.yaxis.set_minor_locator(AutoMinorLocator())
    axis_c_right.spines["right"].set_color("red")

    colormap = mpl.colormaps["Spectral"]
    normalization = Normalize(vmin=0.0, vmax=0.4)
    panel_d_traces: list[plt.Line2D] = []
    for offset, curve in zip(
        result.delta_g_red_v,
        result.current_a_cm2,
        strict=True,
    ):
        panel_d_traces.append(
            axis_d.plot(
                result.voltage_v,
                curve * 1.0e3,
                color=colormap(normalization(offset)),
                linewidth=1.05,
            )[0]
        )
    axis_d.set(
        xlim=(0.0, 0.8),
        ylim=(0.0, current_ymax),
        xlabel="Applied potential (V)",
        ylabel=r"$J$ (mA cm$^{-2}$)",
    )
    axis_d.yaxis.labelpad = -2
    colorbar_axis = axis_d.inset_axes((0.57, 0.76, 0.31, 0.045))
    colorbar = figure.colorbar(
        mpl.cm.ScalarMappable(norm=normalization, cmap=colormap),
        cax=colorbar_axis,
        orientation="horizontal",
    )
    colorbar.set_label(
        r"$|\Delta G_{\mathrm{red}}|$ (V)",
        fontsize=9,
        fontweight="bold",
        labelpad=2,
    )
    colorbar.ax.tick_params(labelsize=8, length=3, pad=2)
    colorbar.set_ticks((0.4, 0.2, 0.0))
    colorbar.ax.xaxis.set_label_position("top")
    colorbar.ax.xaxis.set_ticks_position("bottom")
    colorbar.ax.invert_xaxis()

    panel_labels: list[plt.Text] = []
    for label, axis in zip(("(b)", "(c)", "(d)"), axes, strict=True):
        _style_axis(axis)
        panel_labels.append(
            axis.text(
                -0.13,
                1.02,
                label,
                transform=axis.transAxes,
                fontsize=12,
                ha="left",
                va="bottom",
            )
        )

    figure.subplots_adjust(
        left=0.075,
        right=0.965,
        bottom=0.19,
        top=0.88,
        wspace=0.72,
    )
    _validate_layout(
        figure,
        (extraction_label, butler_volmer_label),
        (panel_b_trace, panel_b_transition),
        axis_b,
        colorbar_axis,
        axis_d,
        tuple(panel_d_traces),
        panel_labels[2],
        (axis_c_right.yaxis.label, axis_d.yaxis.label),
    )
    png_path = output_directory / "kopcha_figure1_bcd_reproduction.png"
    pdf_path = output_directory / "kopcha_figure1_bcd_reproduction.pdf"
    figure.savefig(png_path, dpi=300, transparent=True)
    figure.savefig(pdf_path, transparent=True)
    plt.close(figure)
    return png_path, pdf_path


def write_metrics(
    result: OffsetSweepResult,
    output_directory: Path,
) -> Path:
    """Write numerical reproduction landmarks and diagnostics as JSON.

    Args:
        result: Simulated Figure 1 offset sweep.
        output_directory: Directory that will receive the JSON file.

    Returns:
        Path to the generated JSON metrics file.
    """

    peak_current_index = int(np.argmax(result.current_at_zero_a_cm2))
    peak_efficiency_index = int(
        np.argmax(result.power_conversion_efficiency_percent)
    )
    figure_1b_model = np.interp(
        FIGURE_1B_VOLTAGE_V,
        result.voltage_v,
        result.current_a_cm2[0] * 1.0e3,
    )
    figure_1c_current_model = np.interp(
        FIGURE_1C_OFFSET_V,
        result.delta_g_red_v,
        result.current_at_zero_a_cm2 * 1.0e3,
    )
    figure_1c_pce_model = np.interp(
        FIGURE_1C_OFFSET_V,
        result.delta_g_red_v,
        result.power_conversion_efficiency_percent,
    )
    figure_1b_current_rmse = float(
        np.sqrt(
            np.mean(
                (figure_1b_model - FIGURE_1B_CURRENT_MA_CM2) ** 2
            )
        )
    )
    figure_1c_current_rmse = float(
        np.sqrt(
            np.mean(
                (
                    figure_1c_current_model
                    - FIGURE_1C_CURRENT_MA_CM2
                )
                ** 2
            )
        )
    )
    figure_1c_pce_rmse = float(
        np.sqrt(
            np.mean(
                (figure_1c_pce_model - FIGURE_1C_PCE_PERCENT) ** 2
            )
        )
    )
    metrics = {
        "offset_v": result.delta_g_red_v.tolist(),
        "current_at_zero_ma_cm2": (
            result.current_at_zero_a_cm2 * 1.0e3
        ).tolist(),
        "power_conversion_efficiency_percent": (
            result.power_conversion_efficiency_percent.tolist()
        ),
        "open_circuit_voltage_v": result.open_circuit_voltage_v.tolist(),
        "peak_current": {
            "offset_v": float(result.delta_g_red_v[peak_current_index]),
            "current_ma_cm2": float(
                result.current_at_zero_a_cm2[peak_current_index] * 1.0e3
            ),
        },
        "peak_efficiency": {
            "offset_v": float(result.delta_g_red_v[peak_efficiency_index]),
            "efficiency_percent": float(
                result.power_conversion_efficiency_percent[peak_efficiency_index]
            ),
        },
        "maximum_relative_rhs_residual": float(
            np.max(result.relative_rhs_residual)
        ),
        "digitized_source_comparison": {
            "figure_1b_current_rmse_ma_cm2": figure_1b_current_rmse,
            "figure_1c_current_rmse_ma_cm2": figure_1c_current_rmse,
            "figure_1c_pce_rmse_percentage_points": figure_1c_pce_rmse,
            "note": (
                "Diagnostic only: the requested 131 nm BHJ and 98 nm ETL "
                "geometry intentionally differs from the earlier fitted geometry."
            ),
        },
    }
    output_path = output_directory / "kopcha_figure1_bcd_metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    """Run the Figure 1b-d reproduction from the command line.

    Args:
        None.

    Returns:
        None.
    """

    root = Path(__file__).resolve().parents[1]
    output_directory = root / "output"
    offsets = np.linspace(0.0, 0.4, 21)
    voltage = np.linspace(0.0, 0.8, 161)
    result = simulate_offset_sweep(
        offsets,
        voltage,
        KopchaPECParameters(),
    )
    png_path, pdf_path = create_figure(result, output_directory)
    metrics_path = write_metrics(result, output_directory)
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
