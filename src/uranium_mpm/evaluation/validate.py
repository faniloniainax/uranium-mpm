"""Diagnostic statistics, prediction-area validation, audit maps, and reporting plots."""

import math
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


def generate_feature_stack_audit(features_ds: xr.Dataset, output_path: str | Path) -> None:
    """Generate a multi-panel audit map of all features showing footprint, data range, and nodata."""
    vars_list = [v for v in features_ds.data_vars.keys() if features_ds[v].ndim == 2]
    if not vars_list:
        return

    n_vars = len(vars_list)
    n_cols = 4
    n_rows = math.ceil(n_vars / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for i, var_name in enumerate(vars_list):
        ax = axes[i]
        da = features_ds[var_name]
        data = da.values
        valid_pct = round(float(np.sum(~np.isnan(data))) / max(1, data.size) * 100.0, 1)

        im = ax.imshow(data, cmap="viridis", vmin=0.0, vmax=1.0 if "mask" not in var_name else 1)
        ax.set_title(f"{var_name}\n(valide : {valid_pct} %)", fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Blank out any remaining unused subplot slots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Contrôle des indicateurs et de leur couverture spatiale", fontsize=14, y=0.99)
    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close()


def generate_diagnostics_plot(features_ds: xr.Dataset, output_path: str | Path) -> None:
    """Generate land-masked correlation matrix, feature distributions, and P-A curves."""
    vars_list = [
        v for v in features_ds.data_vars.keys()
        if v != "valid_land_mask" and features_ds[v].ndim == 2
    ]
    if not vars_list:
        return

    # Restrict analysis strictly to master land mask
    if "valid_land_mask" in features_ds:
        master_mask = (features_ds["valid_land_mask"].values > 0).ravel()
    else:
        master_mask = slice(None)

    data_dict = {}
    for v in vars_list:
        vals = features_ds[v].values.ravel()
        if isinstance(master_mask, np.ndarray):
            vals = vals[master_mask]
        data_dict[v] = vals

    df = pd.DataFrame(data_dict)
    # Filter rows with at least one observed feature
    df_valid = df[~df.isna().all(axis=1)]

    if len(df_valid) == 0:
        return

    df_clean = df_valid.fillna(df_valid.median(numeric_only=True)).fillna(0.0)
    sample_size = min(50000, len(df_clean))
    df_sample = df_clean.sample(n=sample_size, random_state=42) if sample_size > 0 else df_clean
    corr = df_sample.corr().fillna(0.0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # 1. Correlation heatmap
    cax = axes[0].matshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(cax, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_xticks(range(len(corr.columns)))
    axes[0].set_yticks(range(len(corr.columns)))
    axes[0].set_xticklabels(corr.columns, rotation=90, fontsize=8)
    axes[0].set_yticklabels(corr.columns, fontsize=8)
    axes[0].set_title("Corrélation entre indicateurs", pad=20)

    # 2. Boxplot of normalized distributions
    norm_sample = (df_sample - df_sample.min()) / (df_sample.max() - df_sample.min() + 1e-6)
    axes[1].boxplot([norm_sample[c].values for c in norm_sample.columns], tick_labels=list(norm_sample.columns))
    axes[1].set_xticklabels(norm_sample.columns, rotation=90, fontsize=8)
    axes[1].set_title("Distribution des indicateurs (terres valides)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3. Cumulative Area-Threshold Curve
    thresholds = np.linspace(0.0, 1.0, 50)
    for c in list(df_sample.columns)[:4]:
        vals = df_sample[c].values
        area_pcts = [np.sum(vals >= t) / len(vals) * 100.0 for t in thresholds]
        axes[2].plot(thresholds, area_pcts, label=c)

    axes[2].set_xlabel("Seuil du score")
    axes[2].set_ylabel("Surface au-dessus du seuil (%)")
    axes[2].set_title("Surface cumulée selon le seuil")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200)
    plt.close()


def generate_summary_maps(cfg: Dict[str, Any]) -> None:
    """Generate side-by-side comparison map of knowledge, anomaly, and consensus models with histograms."""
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

    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1])

    cmap = cfg.get("rendering", {}).get("colormap", "turbo")

    # Top row: Maps
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(d_k, cmap=cmap, vmin=0, vmax=1)
    ax0.set_title("Score fondé sur les connaissances")
    ax0.axis("off")
    fig.colorbar(im0, ax=ax0, fraction=0.035, pad=0.02)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(d_a, cmap=cmap, vmin=0, vmax=1)
    ax1.set_title("Score d'anomalie non supervisé")
    ax1.axis("off")
    fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.02)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(d_c, cmap=cmap, vmin=0, vmax=1)
    ax2.set_title("Consensus du potentiel (modulé / pondéré)")
    ax2.axis("off")
    fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.02)

    # Bottom row: Histograms of valid scores
    ax3 = fig.add_subplot(gs[1, 0])
    vk = d_k[~np.isnan(d_k)]
    ax3.hist(vk, bins=40, range=(0, 1), color="#2b5c8f", alpha=0.8)
    ax3.set_title(f"Moyenne : {np.mean(vk):.2f} | 90e centile : {np.percentile(vk, 90):.2f}" if len(vk) > 0 else "")
    ax3.set_xlim(0, 1)

    ax4 = fig.add_subplot(gs[1, 1])
    va = d_a[~np.isnan(d_a)]
    ax4.hist(va, bins=40, range=(0, 1), color="#e27c38", alpha=0.8)
    ax4.set_title(f"Moyenne : {np.mean(va):.2f} | 90e centile : {np.percentile(va, 90):.2f}" if len(va) > 0 else "")
    ax4.set_xlim(0, 1)

    ax5 = fig.add_subplot(gs[1, 2])
    vc = d_c[~np.isnan(d_c)]
    ax5.hist(vc, bins=40, range=(0, 1), color="#358e51", alpha=0.8)
    ax5.set_title(f"Moyenne : {np.mean(vc):.2f} | 90e centile : {np.percentile(vc, 90):.2f}" if len(vc) > 0 else "")
    ax5.set_xlim(0, 1)

    plt.tight_layout()
    out_file = Path(cfg["paths"]["reports"]["mpm_summary"])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=200)
    plt.close()
