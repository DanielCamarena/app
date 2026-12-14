import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ---------------------------------------------------------------------------
# Physical system: exact solution of the 2D heat equation on the unit square
# ---------------------------------------------------------------------------

# Amplitudes of the two Fourier modes in the initial condition.
MODE_AMPLITUDES = {(1, 1): 1.0, (2, 1): 0.35}


def mode_decay_rate(m: int, n: int, alpha: float) -> float:
    """Decay rate of mode sin(m*pi*x) sin(n*pi*y): alpha * pi^2 * (m^2 + n^2)."""
    return alpha * np.pi ** 2 * (m ** 2 + n ** 2)


def generate_plate_temperature(nx: int = 60, ny: int = 60, time_value: float = 0.2, alpha: float = 0.12):
    """Exact solution of T_t = alpha (T_xx + T_yy) on [0, 1] x [0, 1].

    Boundary condition: T = 0 on all four edges (homogeneous Dirichlet).
    Initial condition: T(x, y, 0) = sin(pi x) sin(pi y) + 0.35 sin(2 pi x) sin(pi y).
    Each mode sin(m pi x) sin(n pi y) decays with its own factor
    exp(-alpha pi^2 (m^2 + n^2) t), so the (2, 1) mode fades 2.5 times faster
    than the (1, 1) mode.
    """
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(x, y)

    temperature = np.zeros_like(xx)
    for (m, n), amplitude in MODE_AMPLITUDES.items():
        decay = np.exp(-mode_decay_rate(m, n, alpha) * time_value)
        temperature += amplitude * decay * np.sin(m * np.pi * xx) * np.sin(n * np.pi * yy)

    return x, y, temperature


def create_heatmap_figure(temperature, cmap: str = "inferno", vmin: float = 0.0, vmax=None):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    mesh = ax.imshow(
        temperature,
        origin="lower",
        cmap=cmap,
        aspect="auto",
        extent=(0.0, 1.0, 0.0, 1.0),
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title("Temperature Field in a 2D Plate (exact solution)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Normalized temperature")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Compute estimates (order of magnitude, from standard counting rules)
# ---------------------------------------------------------------------------

N_LAYERS = 6  # assumed depth for every model
ATTENTION_HEADS = 4  # assumed number of attention heads in the Transformer
# Mixed-precision Adam keeps fp16 weights and grads (4 bytes) plus fp32 master
# weights, first and second moments (12 bytes): 16 bytes per parameter.
OPTIMIZER_BYTES_PER_PARAM = 16
# Activations stored for backprop in an MLP: pre- and post-activation values
# per hidden unit, 2 bytes each in fp16.
MLP_ACTIVATION_BYTES_PER_UNIT = 4
# The PDE residual needs T_t, T_xx and T_yy at every collocation point. With
# reverse-mode autodiff that is about one forward pass, one backward pass for
# the first derivatives (~2x) and a backward pass through the gradient graph for
# each second derivative (~2x each): about 7 forward-pass equivalents, which
# training then has to differentiate again.
PINN_RESIDUAL_FACTOR = 7


def _model_widths(model_size_m: float):
    params = model_size_m * 1_000_000
    mlp_width = np.sqrt(params / N_LAYERS)  # P ~ layers * h^2
    transformer_width = np.sqrt(params / (12 * N_LAYERS))  # P ~ 12 * layers * d^2
    return params, mlp_width, transformer_width


def estimate_compute_metrics(
    sensors: int,
    spatial_resolution: int,
    time_steps: int,
    model_size_m: float,
    collocation_points: int,
    epochs: int = 100,
    throughput_tflops: float = 10.0,
):
    """Estimate training FLOPs, memory and GPU-hours for three model families.

    Nothing is trained: these are order-of-magnitude estimates built from
    standard counting rules (2P FLOPs per point forward, 6P with backward,
    quadratic attention, extra autodiff passes for PDE residuals).

    Data-driven models process one snapshot per step: S sensor inputs plus
    G = resolution^2 grid outputs, so L = S + G points (or tokens).
    The PINN is trained full-batch on sensor data, boundary and initial points,
    and collocation points where the PDE residual is enforced.
    """
    params, mlp_width, d_model = _model_widths(model_size_m)
    grid_points = spatial_resolution ** 2
    tokens = sensors + grid_points

    # Training FLOPs per epoch.
    nn_flops = 6 * params * tokens * time_steps
    attention_flops = 3 * 4 * tokens ** 2 * d_model * N_LAYERS * time_steps  # QK^T and AV, fwd + bwd
    transformer_flops = 6 * params * tokens * time_steps + attention_flops

    fit_points = sensors * time_steps + 4 * spatial_resolution * time_steps + grid_points  # data + BC + IC
    pinn_flops = 6 * params * fit_points + 6 * params * PINN_RESIDUAL_FACTOR * collocation_points

    # Memory: weights + gradients + Adam states, plus activations kept for backprop.
    state_bytes = OPTIMIZER_BYTES_PER_PARAM * params
    nn_act_bytes = tokens * N_LAYERS * mlp_width * MLP_ACTIVATION_BYTES_PER_UNIT
    # Korthikanti et al. (2022), per layer and sequence, fp16, no recomputation:
    # L * d * (34 + 5 * heads * L / d) bytes. The L^2 term is the attention matrix.
    transformer_act_bytes = N_LAYERS * tokens * d_model * (34 + 5 * ATTENTION_HEADS * tokens / d_model)
    pinn_act_bytes = (
        (fit_points + PINN_RESIDUAL_FACTOR * collocation_points) * N_LAYERS * mlp_width * MLP_ACTIVATION_BYTES_PER_UNIT
    )

    flops = np.array([nn_flops, transformer_flops, pinn_flops])
    act_gb = np.array([nn_act_bytes, transformer_act_bytes, pinn_act_bytes]) / 1e9
    state_gb = np.full(3, state_bytes / 1e9)
    gpu_hours = flops * epochs / (throughput_tflops * 1e12) / 3600

    summary = pd.DataFrame(
        {
            "Approach": ["Neural Network", "Transformer", "PINN"],
            "Est. FLOPs per epoch (x1e12)": flops / 1e12,
            "Weights + grads + Adam (GB)": state_gb,
            "Activations (GB)": act_gb,
            "Est. memory (GB)": state_gb + act_gb,
            "Est. GPU-hours": gpu_hours,
        }
    )

    return summary


def scaling_sweep(
    parameter: str,
    sensors: int,
    spatial_resolution: int,
    time_steps: int,
    model_size_m: float,
    collocation_points: int,
):
    ranges = {
        "sensors": np.arange(20, 521, 25),
        "spatial_resolution": np.arange(20, 201, 10),
        "time_steps": np.arange(10, 241, 10),
        "model_size_m": np.arange(0.1, 10.1, 0.3),
        "collocation_points": np.arange(500, 30001, 1000),
    }

    records = []
    for value in ranges[parameter]:
        s = sensors
        r = spatial_resolution
        t = time_steps
        m = model_size_m
        c = collocation_points

        if parameter == "sensors":
            s = int(value)
        elif parameter == "spatial_resolution":
            r = int(value)
        elif parameter == "time_steps":
            t = int(value)
        elif parameter == "model_size_m":
            m = float(value)
        else:
            c = int(value)

        summary = estimate_compute_metrics(s, r, t, m, c)
        flops = summary["Est. FLOPs per epoch (x1e12)"]
        records.append(
            {
                "value": value,
                "Neural Network": float(flops.iloc[0]),
                "Transformer": float(flops.iloc[1]),
                "PINN": float(flops.iloc[2]),
            }
        )

    return pd.DataFrame.from_records(records)


def leakage_split_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Incorrect split: random mix across time.
    ax_bad = axes[0]
    ax_bad.set_title("Incorrect Split (Leakage Risk)")
    for i in range(12):
        color = "#2a9d8f" if i % 2 == 0 else "#e76f51"
        ax_bad.add_patch(Rectangle((i, 0), 0.9, 1.0, color=color, alpha=0.85))
    ax_bad.text(0.2, 1.08, "Random train/test snapshots", fontsize=9)
    ax_bad.text(0.2, -0.22, "Temporal neighbors leak future information", fontsize=9)
    ax_bad.set_xlim(0, 12)
    ax_bad.set_ylim(0, 1.2)
    ax_bad.set_xlabel("Time index")
    ax_bad.set_yticks([])

    # Correct split: chronological blocks.
    ax_good = axes[1]
    ax_good.set_title("Correct Split (Chronological)")
    for i in range(8):
        ax_good.add_patch(Rectangle((i, 0), 0.9, 1.0, color="#2a9d8f", alpha=0.9))
    for i in range(8, 12):
        ax_good.add_patch(Rectangle((i, 0), 0.9, 1.0, color="#e76f51", alpha=0.9))
    ax_good.text(0.2, 1.08, "Train on past, test on future", fontsize=9)
    ax_good.text(0.2, -0.22, "Respects causal structure", fontsize=9)
    ax_good.set_xlim(0, 12)
    ax_good.set_ylim(0, 1.2)
    ax_good.set_xlabel("Time index")
    ax_good.set_yticks([])

    fig.tight_layout()
    return fig
