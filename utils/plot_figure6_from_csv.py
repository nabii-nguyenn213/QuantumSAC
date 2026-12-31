"""Plot Figure 6 directly from the saved VQC metrics; NO quantum reruns.

Place this file in:
    <project-root>/utils/plot_figure6_from_csv.py

Expected saved results (from metrics_vqc_max8_both_envs.py):
    <project-root>/results/vqc_metrics_max8/all_metrics.csv
    <project-root>/results/vqc_metrics_max8/LunarLander-v3/metrics.csv
    <project-root>/results/vqc_metrics_max8/InvertedPendulum-v5/metrics.csv

Run:
    python utils/plot_figure6_from_csv.py
    python utils/plot_figure6_from_csv.py --env invertedpendulum
    python utils/plot_figure6_from_csv.py --root /path/to/qsac

The 2 x 3 layout has three architecture columns:
    Top: D_KL, Meyer-Wallach entangling, normalized ED (raw reported values)
    Bottom: absolute ED (line, left y-axis), quantum parameters (bars, right)

Absolute ED is read directly from the saved `effective_dimension` column.
The ED Fisher dimension includes the scalar readout while `quantum_params`
counts quantum-circuit weights only; these distinct quantities are NOT mixed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Works on servers/terminals without a display.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

LAYERS = (1, 2, 4, 6, 8)
ENVIRONMENTS = ("LunarLander-v3", "InvertedPendulum-v5")
CIRCUITS = (
    ("datareuploading", "(a) Data Re-uploading VQC"),
    ("modpooling", "(b) Mod-C Pooling VQC"),
    ("selectionpooling", "(c) Selection Pooling VQC"),
)
REQUIRED_COLUMNS = {
    "environment", "circuit", "layer", "expressibility_dkl",
    "entangling_capability_mean", "effective_dimension",
    "normalized_effective_dimension", "quantum_params",
    "critic_params_including_readout",
}

# Preserve the color/line scheme of your original Figure 6.
C_DKL = "#e41a1c"
C_ENT = "#d95f02"
C_NORM = "#009e73"
C_ED = "#2463a5"
C_PARAM = "#547892"


def load_saved_metrics(input_dir: Path) -> pd.DataFrame:
    """Load either the combined file or both original per-env CSV files."""
    combined = input_dir / "all_metrics.csv"
    if combined.is_file():
        files = [combined]
    else:
        files = [input_dir / env / "metrics.csv" for env in ENVIRONMENTS]
        files = [file for file in files if file.is_file()]
        if not files:
            raise FileNotFoundError(
                f"No metrics CSV found under {input_dir}\n"
                f"Expected {combined} or <environment>/metrics.csv"
            )
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing CSV columns {sorted(missing)}")
        frames.append(frame)
        print(f"Loaded {len(frame):2d} measurements from {path}")
    df = pd.concat(frames, ignore_index=True)
    for col in ("layer", "expressibility_dkl", "entangling_capability_mean",
                "effective_dimension", "normalized_effective_dimension",
                "quantum_params", "critic_params_including_readout"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df[list(REQUIRED_COLUMNS - {"environment", "circuit"})].isna().any().any():
        raise ValueError("Metrics CSV contains missing numeric values")
    return df


def get_environment_data(df: pd.DataFrame, environment: str) -> dict[str, pd.DataFrame]:
    selected = df.loc[df["environment"] == environment].copy()
    if selected.empty:
        raise ValueError(f"No saved data for {environment}")
    selected["layer"] = selected["layer"].astype(int)
    out: dict[str, pd.DataFrame] = {}
    for circuit, _ in CIRCUITS:
        subset = selected.loc[selected["circuit"] == circuit].copy()
        duplicated = subset["layer"].duplicated(keep=False)
        if duplicated.any():
            raise ValueError(
                f"Duplicate measurements for {environment}/{circuit}: "
                f"{subset.loc[duplicated, 'layer'].tolist()}"
            )
        missing = set(LAYERS) - set(subset["layer"].tolist())
        if missing:
            raise ValueError(
                f"Missing {environment}/{circuit} layer(s): {sorted(missing)}. "
                "No interpolation or extrapolation will be performed."
            )
        subset = subset.set_index("layer").loc[list(LAYERS)].reset_index()
        # ED uses the model/Fisher dimension, which includes the scalar readout.
        expected = (
            subset["normalized_effective_dimension"].to_numpy()
            * subset["critic_params_including_readout"].to_numpy()
        )
        measured = subset["effective_dimension"].to_numpy()
        if not np.allclose(measured, expected, atol=1e-4, rtol=1e-4):
            raise ValueError(
                f"Inconsistent absolute and normalized ED for {environment}/{circuit}. "
                "Inspect effective_dimension, normalized_effective_dimension, "
                "and critic_params_including_readout."
            )
        out[circuit] = subset
    return out


def plot_environment(df: pd.DataFrame, env: str, output_dir: Path) -> None:
    by_circuit = get_environment_data(df, env)
    x = np.asarray(LAYERS, dtype=float)
    # Shared scales allow visually fair comparison across the three architectures.
    absolute_max = max(float(a["effective_dimension"].max()) for a in by_circuit.values())
    params_max = max(float(a["quantum_params"].max()) for a in by_circuit.values())
    dkl_max = max(float(a["expressibility_dkl"].max()) for a in by_circuit.values())
    top_limit = max(1.05, dkl_max * 1.08)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(
        2, 3, figsize=(18.5, 9.5), sharex="col", sharey="row"
    )
    for col, (circuit, title) in enumerate(CIRCUITS):
        data = by_circuit[circuit]
        ax_top = axes[0, col]
        ax_bottom = axes[1, col]

        # Top row: These are stored metrics, NOT min-max-scaled plotting values.
        ax_top.plot(x, data["expressibility_dkl"], marker="o", ms=6,
                    color=C_DKL, lw=2.2, label=r"Expressibility $D_{KL}$", zorder=4)
        ax_top.plot(x, data["entangling_capability_mean"], marker="s", ms=6,
                    color=C_ENT, linestyle="--", lw=2.2, label="Entangling capability", zorder=4)
        ax_top.plot(x, data["normalized_effective_dimension"], marker="^", ms=7,
                    color=C_NORM, linestyle="-.", lw=2.2, label="Normalized ED", zorder=4)
        ax_top.set_ylim(0.0, top_limit)
        ax_top.set_title(title, pad=10)
        ax_top.grid(alpha=0.22, linestyle="--")
        if col == 0:
            ax_top.set_ylabel("Metric value (unscaled)")
        ax_top.set_xticks(LAYERS)

        # Bottom row: Actual (absolute) ED vs the quantum-only parameter count.
        # Use separate physical axes, never min-max normalize these two quantities.
        right = ax_bottom.twinx()
        right.bar(x, data["quantum_params"], width=0.42, color=C_PARAM,
                  edgecolor="black", linewidth=0.45, alpha=0.48,
                  label="Quantum parameters", zorder=1)
        right.set_ylim(0, params_max * 1.20)
        if col == 2:
            right.set_ylabel("Quantum parameters (excluding readout)")
        else:
            right.tick_params(axis="y", right=False, labelright=False)
            right.spines["right"].set_visible(False)

        # Draw ED above the translucent bars.
        ax_bottom.set_zorder(right.get_zorder() + 1)
        ax_bottom.patch.set_visible(False)
        ax_bottom.plot(x, data["effective_dimension"], marker="D", ms=6.5,
                       color=C_ED, lw=2.6, label="Absolute ED", zorder=5)
        ax_bottom.set_ylim(0.0, absolute_max * 1.20)
        ax_bottom.set_xlabel("Number of VQC layers")
        ax_bottom.set_xticks(LAYERS)
        ax_bottom.grid(alpha=0.22, linestyle="--")
        if col == 0:
            ax_bottom.set_ylabel("Absolute effective dimension")

    fig.suptitle(f"VQC Metrics for the {env} Critic Setting",
                 fontsize=19, fontweight="bold", y=0.98)
    handles = [
        Line2D([0], [0], color=C_DKL, lw=2, marker="o", label=r"Expressibility $D_{KL}$"),
        Line2D([0], [0], color=C_ENT, lw=2, ls="--", marker="s", label="Entangling capability"),
        Line2D([0], [0], color=C_NORM, lw=2, ls="-.", marker="^", label="Normalized ED"),
        Line2D([0], [0], color=C_ED, lw=2.5, marker="D", label="Absolute ED"),
        Patch(facecolor=C_PARAM, edgecolor="black", alpha=0.6, label="Quantum parameters"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5,
               bbox_to_anchor=(0.50, 0.928), fontsize=11, frameon=True)
    fig.subplots_adjust(left=0.072, right=0.914, bottom=0.105,
                        top=0.80, hspace=0.33, wspace=0.13)
    fig.text(0.50, 0.025,
             "Absolute ED and normalized ED include the scalar readout in the Fisher parameter dimension; "
             "bars count quantum-circuit parameters only.",
             ha="center", va="center", fontsize=9.5, color="0.3")
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f"figure6_{env}_critic_revised"
    for ext in ("png", "pdf", "svg"):
        dest = prefix.with_suffix(f".{ext}")
        fig.savefig(dest, dpi=300 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
        print(f"Saved {dest}")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Redraw Figure 6 from saved metrics.csv without quantum simulation.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                   help="QSAC project root; default is parent of ./utils/")
    p.add_argument("--input-dir", type=Path, default=None,
                   help="Metrics directory; default ./results/vqc_metrics_max8/")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Output directory; default results/vqc_metrics_max8/figure6_plots/")
    p.add_argument("--env", choices=("all", "lunarlander", "invertedpendulum"), default="all")
    args = p.parse_args()
    root = args.root.resolve()
    input_dir = (args.input_dir or root / "results" / "vqc_metrics_max8").resolve()
    output_dir = (args.output_dir or input_dir / "figure6_plots").resolve()
    data = load_saved_metrics(input_dir)
    selected = (ENVIRONMENTS if args.env == "all" else
                (ENVIRONMENTS[0],) if args.env == "lunarlander" else (ENVIRONMENTS[1],))
    for env in selected:
        plot_environment(data, env, output_dir)
    print("Completed: plot-only. No metric recomputation or QSAC training performed.")


if __name__ == "__main__":
    main()
