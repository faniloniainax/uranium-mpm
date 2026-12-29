"""Diagnostic statistics, prediction-area validation, and reporting plots."""

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr


def compute_prediction_area_stats(raster_arr: np.ndarray) -> Dict[str, float]:
    """Compute prospective surface area coverage for thresholds >0.6, >0.7, >0.8."""
    valid_data = raster_arr[~np.isnan(raster_arr)]
    total_cells = len(valid_data)
    if total_cells == 0:
        return {"area_pct_gt_0_6": 0.0, "area_pct_gt_0_7": 0.0, "area_pct_gt_0_8": 0.0}

    pct_60 = float(np.sum(valid_data >= 0.6) / total_cells * 100.0)
    pct_70 = float(np.sum(valid_data >= 0.7) / total_cells * 100.0)
    pct_80 = float(np.sum(valid_data >= 0.8) / total_cells * 100.0)

    return {
        "area_pct_gt_0_6": round(pct_60, 2),
        "area_pct_gt_0_7": round(pct_70, 2),
        "area_pct_gt_0_8": round(pct_80, 2),
    }


def generate_diagnostics_plot(features_ds: xr.Dataset, output_path: str | Path) -> None:
    """Generate correlation matrix and distribution diagnostics."""
    vars_list = list(features_ds.data_vars.keys())
    if not vars_list:
        return

    data_dict = {}
    for v in vars_list:
        data_dict[v] = features_ds[v].values.ravel()

    df = pd.DataFrame(data_dict)
    valid_mask = ~df.isna().all(axis=1)
    df_valid = df[valid_mask]

    if len(df_valid) == 0:
        return

    # Impute remaining missing values with column medians for correlations
    df_clean = df_valid.fillna(df_valid.median(numeric_only=True)).fillna(0.0)
    sample_size = min(50000, len(df_clean))
    df_sample = df_clean.sample(n=sample_size, random_state=42) if sample_size > 0 else df_clean
    corr = df_sample.corr().fillna(0.0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Correlation heatmap
    cax = axes[0].matshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(cax, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_xticks(range(len(corr.columns)))
    axes[0].set_yticks(range(len(corr.columns)))
    axes[0].set_xticklabels(corr.columns, rotation=90, fontsize=8)
    axes[0].set_yticklabels(corr.columns, fontsize=8)
    axes[0].set_title("Feature Inter-Correlation", pad=20)

    # Boxplot of normalized distributions
    norm_sample = (df_sample - df_sample.min()) / (df_sample.max() - df_sample.min() + 1e-6)
    axes[1].boxplot([norm_sample[c].values for c in norm_sample.columns], tick_labels=list(norm_sample.columns))
    axes[1].set_xticklabels(norm_sample.columns, rotation=90, fontsize=8)
    axes[1].set_title("Normalized Feature Distributions")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    plt.close()


def generate_summary_maps(cfg: Dict[str, Any]) -> None:
    """Generate side-by-side comparison map of knowledge, anomaly, and consensus models."""
    paths = cfg["paths"]["processed"]
    knowledge_p = Path(paths["knowledge_tif"])
    anomaly_p = Path(paths["anomaly_tif"])
    consensus_p = Path(paths["consensus_tif"])

    if not (knowledge_p.exists() and anomaly_p.exists() and consensus_p.exists()):
        return

    with rasterio.open(knowledge_p) as s1, rasterio.open(anomaly_p) as s2, rasterio.open(consensus_p) as s3:
        d_k = s1.read(1)
        d_a = s2.read(1)
        d_c = s3.read(1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    cmap = cfg.get("rendering", {}).get("colormap", "turbo")

    im0 = axes[0].imshow(d_k, cmap=cmap, vmin=0, vmax=1)
    axes[0].set_title("Knowledge-Driven MPM Score")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.035, pad=0.02)

    im1 = axes[1].imshow(d_a, cmap=cmap, vmin=0, vmax=1)
    axes[1].set_title("Unsupervised Anomaly Score")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.035, pad=0.02)

    im2 = axes[2].imshow(d_c, cmap=cmap, vmin=0, vmax=1)
    axes[2].set_title("Consensus Prospectivity (0.75 K + 0.25 A)")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.035, pad=0.02)

    plt.tight_layout()
    out_file = Path(cfg["paths"]["reports"]["mpm_summary"])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=200)
    plt.close()
