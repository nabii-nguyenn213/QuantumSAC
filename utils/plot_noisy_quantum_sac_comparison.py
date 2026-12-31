#!/usr/bin/env python3
"""Compare noisy and noiseless Quantum SAC on InvertedPendulum-v5.

The script creates one actor plot and one critic plot from TensorBoard-exported
CSV files containing ``Step`` and ``Value`` columns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOISY_DIR = PROJECT_ROOT / "results" / "final_comparison" / "quantum_noisy"
DEFAULT_CLEAN_DIR = (
    PROJECT_ROOT / "results" / "final_comparison" / "InvertedPendulum"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "final_comparison" / "InvertedPendulum" / "plots"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate actor and critic comparison plots for noisy and noiseless "
            "Quantum SAC on InvertedPendulum-v5."
        )
    )
    parser.add_argument(
        "--noisy-dir",
        type=Path,
        default=DEFAULT_NOISY_DIR,
        help=f"Directory containing noisy run CSVs (default: {DEFAULT_NOISY_DIR})",
    )
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=DEFAULT_CLEAN_DIR,
        help=f"Directory containing noiseless run CSVs (default: {DEFAULT_CLEAN_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory in which plots are saved (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=10,
        help="Moving-average window in episodes (default: 10)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively after saving them",
    )
    args = parser.parse_args()
    if args.smoothing_window < 1:
        parser.error("--smoothing-window must be at least 1")
    return args


def load_run(path: Path, smoothing_window: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Result CSV not found: {path}")

    frame = pd.read_csv(path)
    required = {"Step", "Value"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"{path} must contain Step and Value columns; found {frame.columns.tolist()}"
        )

    frame = frame.loc[:, ["Step", "Value"]].copy()
    frame["Step"] = pd.to_numeric(frame["Step"], errors="coerce")
    frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce")
    frame = frame.dropna().sort_values("Step").drop_duplicates("Step", keep="last")
    if frame.empty:
        raise ValueError(f"No valid Step/Value rows found in {path}")

    frame["SmoothedReturn"] = frame["Value"].rolling(
        window=smoothing_window, min_periods=1
    ).mean()
    frame["StepThousands"] = frame["Step"] / 1_000.0
    return frame


def plot_pair(
    clean: pd.DataFrame,
    noisy: pd.DataFrame,
    component: str,
    smoothing_window: int,
    output_dir: Path,
    show: bool,
) -> tuple[Path, Path]:
    common_end = min(clean["Step"].max(), noisy["Step"].max())
    clean = clean.loc[clean["Step"] <= common_end]
    noisy = noisy.loc[noisy["Step"] <= common_end]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(
        clean["StepThousands"],
        clean["SmoothedReturn"],
        color="#0072B2",
        linewidth=2,
        label=f"Quantum {component}",
    )
    ax.plot(
        noisy["StepThousands"],
        noisy["SmoothedReturn"],
        color="#D55E00",
        linewidth=2,
        label=f"Noisy Quantum {component}",
    )
    ax.set_title(f"InvertedPendulum-v5 — Quantum {component} Comparison")
    ax.set_xlabel("Environment Steps (×10³)")
    ax.set_ylabel(f"Episode Return ({smoothing_window}-Episode Moving Average)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"noisy_vs_quantum_{component.lower()}"
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    comparisons = {
        "Actor": (
            args.clean_dir / "quantum_actor.csv",
            args.noisy_dir / "quantum_noisy_actor_inverted_pendulum.csv",
        ),
        "Critic": (
            args.clean_dir / "quantum_critic_mod_c_pooling.csv",
            # The source artifact currently has a duplicated .csv suffix.
            args.noisy_dir / "quantum_noisy_critic_inverted_pendulum.csv.csv",
        ),
    }

    for component, (clean_path, noisy_path) in comparisons.items():
        clean = load_run(clean_path, args.smoothing_window)
        noisy = load_run(noisy_path, args.smoothing_window)
        saved_paths = plot_pair(
            clean,
            noisy,
            component,
            args.smoothing_window,
            args.output_dir,
            args.show,
        )
        print(f"Saved {component.lower()} comparison:")
        for path in saved_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()
