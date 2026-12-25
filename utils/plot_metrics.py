import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Change these names to match your real CSV files
FILES = {
    "Data Reuploading VQC": "results/metrics/Datareuploading/metrics_qsac_fixed/metrics.csv",
    "Mod-C Pooling VQC": "results/metrics/ModPooling/modpooling_metrics/metrics.csv",
    "Selection Pooling VQC": "results/metrics/SelectionPooling/selection_metrics/metrics.csv",
}

def get_data(filepath):
    return pd.read_csv(filepath)

reuploading_df = get_data(FILES["Data Reuploading VQC"])
mod_c_df = get_data(FILES["Mod-C Pooling VQC"])
selection_df = get_data(FILES["Selection Pooling VQC"])

def extract_data(df):
    df = df.copy()
    df = df.sort_values("layer")
    df = df.drop_duplicates(subset="layer", keep="last")

    data = {
        "layer": df["layer"].to_numpy(),
        "entangling_capability_mean": df["entangling_capability_mean"].to_numpy(),
        "effective_dimension": df["effective_dimension"].to_numpy(),
        "normalized_effective_dimension": df["normalized_effective_dimension"].to_numpy(),
        "expressibility_dkl": df["expressibility_dkl"].to_numpy(),
        "quantum_params": df["quantum_params"].to_numpy(),
    }
    return data

datareuploading_extract = extract_data(reuploading_df)
mod_c_extract = extract_data(mod_c_df)
selection_extract = extract_data(selection_df)

def plot_all_metrics(save_dir="results/metrics/combined_plots"):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "Data Reuploading VQC": datareuploading_extract,
        "Mod-C Pooling VQC": mod_c_extract,
        "Selection Pooling VQC": selection_extract,
    }

    # ============================================================
    # 1) ONE FIGURE, MULTIPLE SUBPLOTS
    # each subplot = one circuit
    # inside each subplot = all 0-1 metrics
    # ============================================================
    zero_one_metrics = {
        "entangling_capability_mean": "Entangling Capability",
        "normalized_effective_dimension": "Normalized Effective Dimension",
        "expressibility_dkl": "Expressibility DKL",
    }

    linestyles = {
        "entangling_capability_mean": "-",
        "normalized_effective_dimension": "--",
        "expressibility_dkl": ":",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    axes = axes.flatten()

    for ax, (model_name, data) in zip(axes, datasets.items()):
        layer = data["layer"]

        for metric_name, metric_label in zero_one_metrics.items():
            ax.plot(
                layer,
                data[metric_name],
                marker="o",
                linewidth=2,
                linestyle=linestyles[metric_name],
                label=metric_label
            )

        ax.set_title(model_name)
        ax.set_xlabel("Layer / Depth")
        ax.set_ylabel("Metric Value")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("0-1 Range Metrics for Each Circuit", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "zero_one_metrics_subplots.png", dpi=300)
    plt.show()

    # ============================================================
    # 2) ONE FIGURE, 2 SUBPLOTS
    # left  = effective dimension for 3 models
    # right = quantum params for 3 models
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Effective Dimension subplot
    ax = axes[0]
    for model_name, data in datasets.items():
        ax.plot(
            data["layer"],
            data["effective_dimension"],
            marker="o",
            linewidth=2,
            label=model_name
        )

    ax.set_title("Effective Dimension")
    ax.set_xlabel("Layer / Depth")
    ax.set_ylabel("Effective Dimension")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Quantum Params subplot
    ax = axes[1]
    for model_name, data in datasets.items():
        ax.plot(
            data["layer"],
            data["quantum_params"],
            marker="o",
            linewidth=2,
            label=model_name
        )

    ax.set_title("Quantum Parameters")
    ax.set_xlabel("Layer / Depth")
    ax.set_ylabel("Number of Quantum Parameters")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Effective Dimension and Quantum Parameters", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / "effective_dimension_and_quantum_params.png", dpi=300)
    plt.show()

plot_all_metrics()
