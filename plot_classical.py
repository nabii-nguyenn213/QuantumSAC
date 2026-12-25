
#!/usr/bin/env python3
"""Plot classical SAC episode-return curves for four MuJoCo/Gymnasium environments.

Default input structure:
    ./results/plots/csv/Classical/
        HalfCheetah-v5/
        Hopper-v5/
        LunarLander-v3/
        Walker2d-v5/

Default output directory:
    ./results/plots/figures/Classical/

The script uses one shared legend for the whole 2x2 figure and gives each
configuration a distinct line style + marker in addition to color.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
ENVIRONMENTS = [
    ("HalfCheetah-v5", "(a) HalfCheetah-v5"),
    ("Hopper-v5", "(b) Hopper-v5"),
    ("LunarLander-v3", "(c) LunarLander-v3"),
    ("Walker2d-v5", "(d) Walker2d-v5"),
]

# Mapping follows the order used in your previous plot.
RUNS = [
    {
        "file": "run-.-tag-episode_return.csv",
        "label": "actor=[256, 256] critic=[256, 256]",
        "linestyle": "-",
        "marker": "o",
    },
    {
        "file": "run-.-tag-episode_return_2.csv",
        "label": "actor=[64, 64] critic=[256, 256]",
        "linestyle": "--",
        "marker": "s",
    },
    {
        "file": "run-.-tag-episode_return_3.csv",
        "label": "actor=[256, 256] critic=[64, 64]",
        "linestyle": "-.",
        "marker": "^",
    },
    {
        "file": "run-.-tag-episode_return_4.csv",
        "label": "actor=[64, 64] critic=[64, 64]",
        "linestyle": ":",
        "marker": "D",
    },
]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def load_curve(csv_path: Path, smooth_window: int) -> tuple[pd.Series, pd.Series]:
    """Load TensorBoard-exported CSV and return Step + smoothed Value."""
    df = pd.read_csv(csv_path)

    required = {"Step", "Value"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df[["Step", "Value"]].dropna().sort_values("Step")

    if smooth_window > 1:
        values = df["Value"].rolling(window=smooth_window, min_periods=1).mean()
    else:
        values = df["Value"]

    return df["Step"], values


def plot_all(input_dir: Path, output_dir: Path, smooth_window: int, dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Paper-friendly defaults. Matplotlib will fall back automatically if the
    # preferred serif font is not installed.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.3))
    axes = axes.ravel()

    legend_handles = None
    legend_labels = None

    for ax, (env_name, panel_label) in zip(axes, ENVIRONMENTS):
        env_dir = input_dir / env_name

        for run in RUNS:
            csv_path = env_dir / run["file"]
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing CSV file: {csv_path}")

            steps, returns = load_curve(csv_path, smooth_window)

            # Show only a modest number of markers, independent of CSV length.
            marker_every = max(1, len(steps) // 18)

            ax.plot(
                steps,
                returns,
                label=run["label"],
                linestyle=run["linestyle"],
                marker=run["marker"],
                markevery=marker_every,
                markersize=4.0,
                linewidth=1.7,
            )

        ax.set_title(f"{env_name} Episode Returns")
        ax.set_xlabel("Step")
        ax.set_ylabel("Episode Return")

        # Force a consistent scientific-notation style such as ×10^5.
        ax.ticklabel_format(axis="x", style="sci", scilimits=(5, 5), useMathText=True)

        # Panel label under each subplot.
        ax.text(
            0.5,
            -0.27,
            panel_label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontweight="bold",
        )

        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    # One shared legend for all four subplots.
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=True,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.22,
        top=0.95,
        wspace=0.24,
        hspace=0.52,
    )

    png_path = output_dir / "classical_episode_returns.png"
    pdf_path = output_dir / "classical_episode_returns.pdf"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 2x2 classical episode-return curves with a shared legend."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("./results/plots/csv/Classical"),
        help="Folder containing the four environment subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results/plots/figures/Classical"),
        help="Folder where the figure will be saved.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=20,
        help="Rolling-mean window. Use 1 to disable smoothing. Default: 20.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG resolution. Default: 300.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smooth < 1:
        raise ValueError("--smooth must be >= 1")

    plot_all(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        smooth_window=args.smooth,
        dpi=args.dpi,
    )
