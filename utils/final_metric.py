import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter


# ============================================================
# COLORS
# Change metric colors here
# ============================================================

COLORS = {
    "expressibility": "#eb1000",
    "entangling": "#D55E00",
    "effective_dimension": "#009E73",
    "parameters": "#0e4f7d",
}


# ============================================================
# CSV FILES FOR EACH ENVIRONMENT
# ============================================================

FILES_BY_ENV = {

    # --------------------------------------------------------
    # LunarLander-v3
    # --------------------------------------------------------
    "lunarlander": {
        "Data Re-uploading VQC":
            "results/metrics/Datareuploading/"
            "metrics_qsac_fixed/metrics.csv",

        "Mod-C Pooling VQC":
            "results/metrics/ModPooling/"
            "modpooling_metrics/metrics.csv",

        "Selection Pooling VQC":
            "results/metrics/SelectionPooling/"
            "selection_metrics/metrics.csv",
    },

    # --------------------------------------------------------
    # Hopper-v5
    # --------------------------------------------------------
    "hopper": {
        "Data Re-uploading VQC":
            "results/hopper/"
            "metrics_datareuploading/metrics.csv",

        "Mod-C Pooling VQC":
            "results/hopper/"
            "metrics_modpooling_mod_c_partial_keep_control_drops_1/"
            "metrics.csv",

        "Selection Pooling VQC":
            "results/hopper/"
            "metrics_selectionpooling_partial_keep_control_drops_1/"
            "metrics.csv",
    },

    # --------------------------------------------------------
    # InvertedPendulum-v5
    # --------------------------------------------------------
    "invertedpendulum": {
        "Data Re-uploading VQC":
            "results/invertedpendulum/"
            "metrics_datareuploading/metrics.csv",

        "Mod-C Pooling VQC":
            "results/invertedpendulum/"
            "metrics_modpooling_mod_c_partial_keep_control_drops_1/"
            "metrics.csv",

        "Selection Pooling VQC":
            "results/invertedpendulum/"
            "metrics_selectionpooling_partial_keep_control_drops_1/"
            "metrics.csv",
    },
}


# ============================================================
# ENVIRONMENT DISPLAY NAMES
# ============================================================

ENVIRONMENT_NAMES = {
    "lunarlander": "LunarLander-v3",
    "hopper": "Hopper-v5",
    "invertedpendulum": "InvertedPendulum-v5",
}


# ============================================================
# LOAD DATA
# ============================================================

def get_data(filepath):
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"\nCSV file not found:\n"
            f"{filepath.resolve()}\n"
        )

    return pd.read_csv(filepath)


def extract_data(df):
    df = df.copy()

    # Sort by VQC depth
    df = df.sort_values("layer")

    # If the CSV contains duplicate layer entries,
    # keep only the latest one
    df = df.drop_duplicates(
        subset="layer",
        keep="last"
    )

    return {
        "layer":
            df["layer"].to_numpy(),

        "expressibility_dkl":
            df["expressibility_dkl"].to_numpy(),

        "entangling_capability_mean":
            df["entangling_capability_mean"].to_numpy(),

        "normalized_effective_dimension":
            df["normalized_effective_dimension"].to_numpy(),

        "quantum_params":
            df["quantum_params"].to_numpy(),
    }


# ============================================================
# LOAD ALL THREE CIRCUITS
# ============================================================

def load_datasets(environment):
    files = FILES_BY_ENV[environment]

    datasets = {}

    for model_name, filepath in files.items():

        print(
            f"Loading {model_name}:\n"
            f"  {filepath}"
        )

        df = get_data(filepath)

        datasets[model_name] = extract_data(df)

    return datasets


# ============================================================
# PLOT
# ============================================================

def plot_all_models(
    environment,
    datasets,
    save_root="results/metrics/combined_plots",
):
    environment_name = ENVIRONMENT_NAMES[environment]

    # ========================================================
    # OUTPUT LOCATION
    # ========================================================

    save_dir = Path(save_root) / environment

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = f"{environment}_all_vqc_metrics.png"

    save_path = save_dir / filename


    # ========================================================
    # CREATE ONE FIGURE WITH THREE SUBPLOTS
    # ========================================================

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(18, 5.5),
        sharey=True
    )


    # ========================================================
    # MAIN TITLE
    # ========================================================

    fig.suptitle(
        f"VQC Metrics for the {environment_name} Critic Setting",
        fontsize=15,
        fontweight="bold",
        y=1.08
    )


    # ========================================================
    # SUBPLOT TITLES
    # ========================================================

    subplot_titles = {
        "Data Re-uploading VQC":
            "(a) Data Re-uploading VQC",

        "Mod-C Pooling VQC":
            "(b) Mod-C Pooling VQC",

        "Selection Pooling VQC":
            "(c) Selection Pooling VQC",
    }


    # ========================================================
    # SAME PARAMETER SCALE FOR ALL THREE CIRCUITS
    # ========================================================

    max_params = max(
        np.max(data["quantum_params"])
        for data in datasets.values()
    )

    param_ylim = max_params * 1.12


    # ========================================================
    # LEGEND STORAGE
    # ========================================================

    legend_handles = []
    legend_labels = []


    # ========================================================
    # PLOT EACH CIRCUIT
    # ========================================================

    for i, (ax, (model_name, data)) in enumerate(
        zip(axes, datasets.items())
    ):

        layers = data["layer"]

        expressibility = data[
            "expressibility_dkl"
        ]

        entangling = data[
            "entangling_capability_mean"
        ]

        effective_dim = data[
            "normalized_effective_dimension"
        ]

        params = data[
            "quantum_params"
        ]


        # ====================================================
        # LEFT Y-AXIS
        # ====================================================

        # ----------------------------------------------------
        # Expressibility D_KL
        # ----------------------------------------------------

        line1, = ax.plot(
            layers,
            expressibility,

            color=COLORS["expressibility"],

            marker="o",
            markersize=6,

            linestyle="-",
            linewidth=2,

            label=r"Expressibility $D_{KL}$",

            zorder=3
        )


        # ----------------------------------------------------
        # Entangling Capacity
        # ----------------------------------------------------

        line2, = ax.plot(
            layers,
            entangling,

            color=COLORS["entangling"],

            marker="s",
            markersize=6,

            linestyle="--",
            linewidth=2,

            label="Entangling Capacity",

            zorder=3
        )


        # ----------------------------------------------------
        # Normalized Effective Dimension
        # ----------------------------------------------------

        line3, = ax.plot(
            layers,
            effective_dim,

            color=COLORS["effective_dimension"],

            marker="^",
            markersize=6,

            linestyle="-.",
            linewidth=2,

            label="Normalized Effective Dimension",

            zorder=3
        )


        # ====================================================
        # LEFT AXIS SETTINGS
        # ====================================================

        ax.set_xlabel(
            "Number of VQC Layers",
            fontsize=11
        )

        # These three metrics are normalized / bounded
        ax.set_ylim(
            0,
            1.05
        )

        # Show actual evaluated layer values
        ax.set_xticks(
            layers
        )

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.6,
            alpha=0.4
        )

        ax.set_title(
            subplot_titles[model_name],
            fontsize=12
        )

        # Only first subplot shows left-axis label
        if i == 0:

            ax.set_ylabel(
                "Metric Value",
                fontsize=11
            )


        # ====================================================
        # RIGHT Y-AXIS
        # QUANTUM PARAMETERS
        # ====================================================

        ax2 = ax.twinx()


        # ----------------------------------------------------
        # Parameter bars
        # ----------------------------------------------------

        bars = ax2.bar(
            layers,
            params,

            width=0.8,

            color=COLORS["parameters"],

            alpha=0.85,

            edgecolor="black",
            linewidth=0.8,

            label="Quantum Parameters",

            zorder=1
        )


        # ====================================================
        # SAME PARAMETER SCALE FOR ALL THREE CIRCUITS
        # ====================================================

        ax2.set_ylim(
            0,
            param_ylim
        )


        # ====================================================
        # PARAMETER NUMBER FORMAT
        # ====================================================

        formatter = ScalarFormatter(
            useMathText=True
        )

        formatter.set_powerlimits(
            (3, 3)
        )

        ax2.yaxis.set_major_formatter(
            formatter
        )


        # Only last subplot shows right y-axis numbers/label
        if i == len(axes) - 1:

            ax2.set_ylabel(
                "Number of Quantum Parameters",
                fontsize=11
            )

        else:

            ax2.tick_params(
                axis="y",
                labelright=False
            )


        # ====================================================
        # MAKE METRIC LINES APPEAR ABOVE PARAMETER BARS
        # ====================================================

        ax2.set_zorder(0)
        ax.set_zorder(1)

        ax.patch.set_alpha(0)


        # ====================================================
        # SHARED LEGEND
        # ====================================================

        if i == 0:

            legend_handles = [
                line1,
                line2,
                line3,
                bars
            ]

            legend_labels = [
                r"Expressibility $D_{KL}$",
                "Entangling Capacity",
                "Normalized Effective Dimension",
                "Quantum Parameters"
            ]


    # ========================================================
    # ONE LEGEND FOR THE ENTIRE FIGURE
    # ========================================================

    fig.legend(
        legend_handles,
        legend_labels,

        loc="upper center",

        ncol=4,

        bbox_to_anchor=(
            0.5,
            1.015
        ),

        frameon=True,

        fontsize=10
    )


    # ========================================================
    # LAYOUT
    # ========================================================

    plt.tight_layout(
        rect=[
            0,
            0,
            1,
            0.90
        ]
    )


    # ========================================================
    # SAVE PNG
    # ========================================================

    fig.savefig(
        save_path,

        dpi=300,

        bbox_inches="tight",

        format="png"
    )


    print(
        "\n========================================"
    )

    print(
        "PNG saved successfully:"
    )

    print(
        save_path.resolve()
    )

    print(
        "========================================\n"
    )


    # ========================================================
    # SHOW FIGURE
    # ========================================================

    plt.show()

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Plot VQC metrics for LunarLander-v3, "
            "Hopper-v5, or InvertedPendulum-v5."
        )
    )


    # ========================================================
    # ENVIRONMENT ARGUMENT
    # ========================================================

    parser.add_argument(
        "--env",

        type=str,

        choices=[
            "lunarlander",
            "hopper",
            "invertedpendulum",
        ],

        default="lunarlander",

        help=(
            "Environment to plot: "
            "'lunarlander', 'hopper', or 'invertedpendulum'. "
            "Default: lunarlander"
        )
    )


    args = parser.parse_args()


    # ========================================================
    # LOAD SELECTED ENVIRONMENT
    # ========================================================

    print(
        f"\nSelected environment: "
        f"{ENVIRONMENT_NAMES[args.env]}\n"
    )


    datasets = load_datasets(
        args.env
    )


    # ========================================================
    # PLOT
    # ========================================================

    plot_all_models(
        environment=args.env,
        datasets=datasets
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
