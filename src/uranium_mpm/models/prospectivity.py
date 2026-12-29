"""Uranium prospectivity modeling combining fuzzy knowledge overlay and unsupervised anomaly detection."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple
import warnings

import joblib
import numpy as np
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xarray as xr

logger = logging.getLogger(__name__)


def export_geotiff_wgs84(
    arr: np.ndarray,
    reference_da: xr.DataArray,
    output_path: str | Path,
) -> None:
    """Reproject 2D array from reference DataArray metric CRS to EPSG:4326 float32 GeoTIFF."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    src_crs = reference_da.rio.crs
    src_transform = reference_da.rio.transform()
    src_height, src_width = arr.shape

    dst_crs = "EPSG:4326"
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, dst_crs, src_width, src_height, *reference_da.rio.bounds()
    )

    dst_arr = np.full((dst_height, dst_width), np.nan, dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reproject(
            source=arr.astype(np.float32),
            destination=dst_arr,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )

    with rasterio.open(
        out_file,
        "w",
        driver="GTiff",
        height=dst_height,
        width=dst_width,
        count=1,
        dtype=np.float32,
        crs=dst_crs,
        transform=dst_transform,
        nodata=np.nan,
    ) as dst:
        dst.write(dst_arr, 1)


def build_knowledge_overlay(
    features_ds: xr.Dataset,
    weights: Dict[str, float] | None = None,
    land_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute knowledge-driven index via pixel-adaptive weighted overlay of fuzzy [0, 1] features."""
    var_names = [v for v in features_ds.data_vars.keys() if v != "valid_land_mask"]
    if not var_names:
        raise ValueError("features_ds contains no data variables.")

    if weights is None:
        weights = {v: 1.0 / len(var_names) for v in var_names}

    active_weights: Dict[str, float] = {}
    for v in var_names:
        w = float(weights.get(v, 0.0))
        if w > 0:
            active_weights[v] = w

    if not active_weights:
        active_weights = {v: 1.0 / len(var_names) for v in var_names}

    total_w = sum(active_weights.values())
    active_weights = {k: v / total_w for k, v in active_weights.items()}

    first_da = features_ds[var_names[0]]
    h, w = first_da.shape
    accum = np.zeros((h, w), dtype=np.float64)
    weight_accum = np.zeros((h, w), dtype=np.float64)

    # Track distributions
    for v, weight in active_weights.items():
        arr = features_ds[v].values.astype(np.float64)
        valid = ~np.isnan(arr)
        if land_mask is not None:
            valid &= land_mask

        # Dynamic contrast stretch on land
        if np.any(valid):
            vals = arr[valid]
            p5 = float(np.percentile(vals, 5.0))
            p95 = float(np.percentile(vals, 95.0))
            if p95 > p5:
                arr = np.clip((arr - p5) / (p95 - p5), 0.0, 1.0)
            else:
                arr = np.clip(arr, 0.0, 1.0)

        accum += np.where(valid, arr * weight, 0.0)
        weight_accum += np.where(valid, weight, 0.0)

    has_data = weight_accum > 0.1
    if land_mask is not None:
        has_data &= land_mask

    score = np.full((h, w), np.nan, dtype=np.float32)
    score[has_data] = np.clip(accum[has_data] / weight_accum[has_data], 0.0, 1.0).astype(np.float32)

    # Linear contrast enhancement across valid land cells to avoid score compression
    valid_score = score[has_data]
    if valid_score.size > 10:
        sp5 = float(np.percentile(valid_score, 2.0))
        sp98 = float(np.percentile(valid_score, 98.0))
        if sp98 > sp5:
            score[has_data] = np.clip((valid_score - sp5) / (sp98 - sp5), 0.0, 1.0).astype(np.float32)

        p95 = float(np.percentile(score[has_data], 95.0))
        mean_val = float(np.mean(score[has_data]))
        if mean_val < 0.25 or p95 < 0.55:
            logger.warning("Knowledge score range is compressed: mean=%.2f, p95=%.2f", mean_val, p95)

    return score


def fit_unsupervised_anomaly(
    features_ds: xr.Dataset,
    cfg: Dict[str, Any],
    land_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, Pipeline]:
    """Fit StandardScaler + PCA + IsolationForest strictly on interior valid land pixels."""
    unsup_cfg = cfg.get("unsupervised", {})
    n_estimators = int(unsup_cfg.get("n_estimators", 150))
    contamination = unsup_cfg.get("contamination", "auto")
    random_state = int(unsup_cfg.get("random_state", 42))
    pca_components = int(unsup_cfg.get("pca_components", 4))

    var_names = [v for v in features_ds.data_vars.keys() if v != "valid_land_mask"]
    first_da = features_ds[var_names[0]]
    shape = first_da.shape

    stacked = np.stack([features_ds[v].values for v in var_names], axis=-1)
    flat = stacked.reshape(-1, len(var_names))

    # Mask strictly to land_mask if available
    if land_mask is not None:
        flat_mask = land_mask.ravel() & (~np.isnan(flat).all(axis=1))
    else:
        flat_mask = ~np.isnan(flat).all(axis=1)

    n_valid = int(np.sum(flat_mask))
    anomaly_map = np.full(flat.shape[0], np.nan, dtype=np.float32)

    n_feats = len(var_names)
    actual_pca_components = max(1, min(pca_components, n_feats, max(1, n_valid - 1)))

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=actual_pca_components, random_state=random_state)),
        ("isolation_forest", IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])

    mask_stats: Dict[str, Any] = {
        "total_pixels": int(flat.shape[0]),
        "valid_land_pixels": n_valid,
        "masked_ratio": float(round((flat.shape[0] - n_valid) / flat.shape[0], 4)),
        "variables": var_names,
        "feature_summary": {},
    }

    if n_valid >= 10:
        valid_data = flat[flat_mask].copy()

        # Document summary stats per variable on valid land
        for idx, v in enumerate(var_names):
            col_v = valid_data[:, idx]
            non_nan = col_v[~np.isnan(col_v)]
            if len(non_nan) > 0:
                mask_stats["feature_summary"][v] = {
                    "min": float(np.min(non_nan)),
                    "p05": float(np.percentile(non_nan, 5.0)),
                    "p50": float(np.median(non_nan)),
                    "p95": float(np.percentile(non_nan, 95.0)),
                    "max": float(np.max(non_nan)),
                    "nan_count": int(np.sum(np.isnan(col_v))),
                }

        # Impute missing values with land medians
        col_medians = np.nanmedian(valid_data, axis=0)
        col_medians = np.nan_to_num(col_medians, nan=0.0)
        nan_indices = np.where(np.isnan(valid_data))
        valid_data[nan_indices] = np.take(col_medians, nan_indices[1])

        scaler = pipeline.named_steps["scaler"]
        pca = pipeline.named_steps["pca"]
        iforest = pipeline.named_steps["isolation_forest"]

        scaled_data = scaler.fit_transform(valid_data)
        pca_data = pca.fit_transform(scaled_data)
        iforest.fit(pca_data)

        # Invert decision function: lower score = anomaly -> higher score = high prospectivity signature
        raw_scores = -iforest.decision_function(pca_data)
        p_min = float(np.percentile(raw_scores, 2.0))
        p_max = float(np.percentile(raw_scores, 98.0))
        if p_max > p_min:
            norm_scores = np.clip((raw_scores - p_min) / (p_max - p_min), 0.0, 1.0)
        else:
            norm_scores = np.full_like(raw_scores, 0.5)

        anomaly_map[flat_mask] = norm_scores.astype(np.float32)
    elif n_valid > 0:
        anomaly_map[flat_mask] = 0.5

    # Save model pipeline and mask stats
    model_save_path = cfg.get("paths", {}).get("models", {}).get("anomaly_model")
    if model_save_path:
        out_p = Path(model_save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, out_p)

    stats_save_path = cfg.get("paths", {}).get("models", {}).get("mask_stats")
    if stats_save_path:
        out_s = Path(stats_save_path)
        out_s.parent.mkdir(parents=True, exist_ok=True)
        with open(out_s, "w", encoding="utf-8") as f:
            json.dump(mask_stats, f, indent=2)

    return anomaly_map.reshape(shape), pipeline


def run_modeling(features_ds: xr.Dataset, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Execute knowledge, anomaly, and consensus modeling, exporting EPSG:4326 GeoTIFFs."""
    first_var = list(features_ds.data_vars.keys())[0]
    ref_da = features_ds[first_var]

    # Use eroded valid land mask from feature stack if present
    land_mask = None
    if "valid_land_mask" in features_ds:
        land_mask = features_ds["valid_land_mask"].values > 0

    weights = cfg.get("weights", {})
    knowledge_score = build_knowledge_overlay(features_ds, weights=weights, land_mask=land_mask)
    anomaly_score, _ = fit_unsupervised_anomaly(features_ds, cfg=cfg, land_mask=land_mask)

    unsup_cfg = cfg.get("unsupervised", {})
    consensus_mode = unsup_cfg.get("consensus_mode", "gated")

    valid_k = ~np.isnan(knowledge_score)
    valid_a = ~np.isnan(anomaly_score)
    both = valid_k & valid_a

    consensus = np.full(knowledge_score.shape, np.nan, dtype=np.float32)

    if consensus_mode == "gated":
        # Gated fusion: anomaly acts as confidence modulation on knowledge
        # consensus = knowledge * (0.5 + 0.5 * anomaly)
        consensus[both] = np.clip(
            knowledge_score[both] * (0.5 + 0.5 * anomaly_score[both]), 0.0, 1.0
        ).astype(np.float32)
        consensus[valid_k & ~valid_a] = knowledge_score[valid_k & ~valid_a]
    else:
        # Linear blend
        w_k = float(unsup_cfg.get("consensus_knowledge_weight", 0.75))
        w_a = float(unsup_cfg.get("consensus_anomaly_weight", 0.25))
        consensus[both] = np.clip(
            w_k * knowledge_score[both] + w_a * anomaly_score[both], 0.0, 1.0
        ).astype(np.float32)
        consensus[valid_k & ~valid_a] = knowledge_score[valid_k & ~valid_a]
        consensus[~valid_k & valid_a] = anomaly_score[~valid_k & valid_a]

    # Re-normalize consensus over valid land to maintain dynamic visual range
    if land_mask is not None:
        c_mask = ~np.isnan(consensus) & land_mask
    else:
        c_mask = ~np.isnan(consensus)

    if np.sum(c_mask) > 10:
        c_p2 = float(np.percentile(consensus[c_mask], 2.0))
        c_p98 = float(np.percentile(consensus[c_mask], 98.0))
        if c_p98 > c_p2:
            consensus[c_mask] = np.clip((consensus[c_mask] - c_p2) / (c_p98 - c_p2), 0.0, 1.0).astype(np.float32)

    model_maps = {
        "knowledge": knowledge_score,
        "anomaly": anomaly_score,
        "consensus": consensus,
    }

    processed_paths = cfg.get("paths", {}).get("processed", {})
    k_path = processed_paths.get("knowledge_tif")
    a_path = processed_paths.get("anomaly_tif")
    c_path = processed_paths.get("consensus_tif")

    if k_path:
        export_geotiff_wgs84(knowledge_score, ref_da, k_path)
    if a_path:
        export_geotiff_wgs84(anomaly_score, ref_da, a_path)
    if c_path:
        export_geotiff_wgs84(consensus, ref_da, c_path)

    return model_maps
