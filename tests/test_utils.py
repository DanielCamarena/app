import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (  # noqa: E402
    OPTIMIZER_BYTES_PER_PARAM,
    PINN_RESIDUAL_FACTOR,
    estimate_compute_metrics,
    generate_plate_temperature,
    scaling_sweep,
)

ALPHA = 0.11
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 has only trapz


def _mode_weight(x, y, field, m, n):
    """Project the field onto sin(m pi x) sin(n pi y) on the unit square."""
    xx, yy = np.meshgrid(x, y)
    basis = np.sin(m * np.pi * xx) * np.sin(n * np.pi * yy)
    integrand = field * basis
    return 4.0 * _trapezoid(_trapezoid(integrand, x, axis=1), y)


def test_field_is_zero_on_all_edges():
    _, _, field = generate_plate_temperature(nx=41, ny=37, time_value=0.3, alpha=ALPHA)
    for edge in (field[0, :], field[-1, :], field[:, 0], field[:, -1]):
        assert np.allclose(edge, 0.0, atol=1e-12)


@pytest.mark.parametrize("t", [0.0, 0.1, 0.4])
def test_each_mode_decays_at_its_own_rate(t):
    x, y, field = generate_plate_temperature(nx=401, ny=401, time_value=t, alpha=ALPHA)
    w11 = _mode_weight(x, y, field, 1, 1)
    w21 = _mode_weight(x, y, field, 2, 1)
    assert w11 == pytest.approx(1.0 * np.exp(-2 * np.pi ** 2 * ALPHA * t), rel=1e-4)
    assert w21 == pytest.approx(0.35 * np.exp(-5 * np.pi ** 2 * ALPHA * t), rel=1e-4)


def test_field_satisfies_heat_equation():
    n, t, dt = 201, 0.2, 1e-5
    x, _, field = generate_plate_temperature(nx=n, ny=n, time_value=t, alpha=ALPHA)
    _, _, later = generate_plate_temperature(nx=n, ny=n, time_value=t + dt, alpha=ALPHA)
    _, _, earlier = generate_plate_temperature(nx=n, ny=n, time_value=t - dt, alpha=ALPHA)
    h = x[1] - x[0]
    dT_dt = (later - earlier) / (2 * dt)
    lap = (
        field[1:-1, 2:] + field[1:-1, :-2] + field[2:, 1:-1] + field[:-2, 1:-1] - 4 * field[1:-1, 1:-1]
    ) / h ** 2
    residual = dT_dt[1:-1, 1:-1] - ALPHA * lap
    assert np.max(np.abs(residual)) < 1e-3 * np.max(np.abs(dT_dt))


BASE = dict(sensors=120, spatial_resolution=80, time_steps=80, model_size_m=1.5, collocation_points=5000)


def test_transformer_attention_grows_quadratically_with_resolution():
    flops = lambda r: estimate_compute_metrics(**{**BASE, "spatial_resolution": r})["Est. FLOPs per epoch (x1e12)"]
    nn_ratio = flops(160).iloc[0] / flops(80).iloc[0]
    tr_ratio = flops(160).iloc[1] / flops(80).iloc[1]
    # Doubling the resolution multiplies the grid points by 4: dense cost ~4x, attention ~16x.
    assert nn_ratio == pytest.approx((120 + 160 ** 2) / (120 + 80 ** 2))
    assert tr_ratio > 10


def test_pinn_collocation_point_costs_residual_factor_times_data_point():
    pinn = lambda c: estimate_compute_metrics(**{**BASE, "collocation_points": c})["Est. FLOPs per epoch (x1e12)"].iloc[2]
    per_collocation = (pinn(6000) - pinn(5000)) / 1000
    pinn_s = lambda s: estimate_compute_metrics(**{**BASE, "sensors": s})["Est. FLOPs per epoch (x1e12)"].iloc[2]
    per_data_point = (pinn_s(121) - pinn_s(120)) / BASE["time_steps"]
    assert per_collocation / per_data_point == pytest.approx(PINN_RESIDUAL_FACTOR)


def test_memory_counts_optimizer_state_and_activations():
    summary = estimate_compute_metrics(**BASE)
    params = BASE["model_size_m"] * 1e6
    assert np.allclose(summary["Weights + grads + Adam (GB)"], OPTIMIZER_BYTES_PER_PARAM * params / 1e9)
    assert (summary["Activations (GB)"] > 0).all()
    assert np.allclose(summary["Est. memory (GB)"], summary["Weights + grads + Adam (GB)"] + summary["Activations (GB)"])


def test_gpu_hours_follow_flops_epochs_and_throughput():
    a = estimate_compute_metrics(**BASE, epochs=100, throughput_tflops=10.0)
    b = estimate_compute_metrics(**BASE, epochs=200, throughput_tflops=20.0)
    expected = a["Est. FLOPs per epoch (x1e12)"] * 1e12 * 100 / 10e12 / 3600
    assert np.allclose(a["Est. GPU-hours"], expected)
    assert np.allclose(a["Est. GPU-hours"], b["Est. GPU-hours"])


@pytest.mark.parametrize(
    "parameter", ["sensors", "spatial_resolution", "time_steps", "model_size_m", "collocation_points"]
)
def test_scaling_sweep_runs_and_is_positive(parameter):
    df = scaling_sweep(parameter, **BASE)
    assert list(df.columns) == ["value", "Neural Network", "Transformer", "PINN"]
    assert (df[["Neural Network", "Transformer", "PINN"]] > 0).all().all()
