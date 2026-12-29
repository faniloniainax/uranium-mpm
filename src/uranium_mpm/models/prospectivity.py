"""Uranium prospectivity modeling combining knowledge-driven and anomaly detection methods."""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import rasterio
import xarray as xr
from sklearn.ensemble import IsolationForest


def _save_raster(
    arr: np.ndarray,
    reference_da: xr.DataArray,
    output_path: str | Path,
) -> None:
    """Save a 2D numpy array to GeoTIFF using coordinates and crs from a reference DataArray."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    height, width = arr.shape
    transform = reference_da.rio.transform()
    crs = reference_da.rio.crs

    with rasterio.open(
        out_file,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=np.float32,
        crs=crs,
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(arr.astype(np.float32), 1)


def compute_knowledge_driven_score(
    features_ds: xr.Dataset,
    weights: Dict[str, float] | None = None,
) -> np.ndarray:
    """Compute knowledge-driven index via weighted linear combination of normalized features."""
    available_vars = list(features_ds.data_vars.keys())
    if not available_vars:
        raise ValueError("Dataset has no data variables for prospectivity modeling.")

    if weights is None:
        weights = {var: 1.0 / len(available_vars) for var in available_vars}

    # Normalize weights across available variables
    active_weights = {var: weights.get(var, 1.0) for var in available_vars}
    total_weight = sum(active_weights.values())
    if total_weight > 0:
        active_weights = {k: v / total_weight for k, v in active_weights.items()}

    first_var = available_vars[0]
    shape = features_ds[first_var].shape
    composite = np.zeros(shape, dtype=np.float64)
    valid_mask = np.zeros(shape, dtype=bool)

    for var, w in active_weights.items():
        data = features_ds[var].values.astype(np.float64)
        has_val = ~np.isnan(data)
        valid_mask |= has_val
        composite += np.nan_to_num(data, nan=0.0) * w

    composite = np.where(valid_mask, composite, np.nan)

    # Scale valid values to [0, 1]
    valid_vals = composite[valid_mask]
    if len(valid_vals) > 0:
        vmin = np.nanmin(valid_vals)
        vmax = np.nanmax(valid_vals)
        if vmax > vmin:
            composite = (composite - vmin) / (vmax - vmin)
        else:
            composite[valid_mask] = 0.5

    return composite.astype(np.float32)


def compute_anomaly_score(
    features_ds: xr.Dataset,
    n_estimators: int = 100,
    random_state: int = 42,
) -> np.ndarray:
    """Compute unsupervised anomaly score using Isolation Forest across feature layers."""
    var_names = list(features_ds.data_vars.keys())
    first_var = var_names[0]
    shape = features_ds[first_var].shape

    stacked = np.stack([features_ds[v].values for v in var_names], axis=-1)
    flat_features = stacked.reshape(-1, len(var_names))

    valid_mask = ~np.isnan(flat_features).any(axis=1)

    anomaly_map = np.full(flat_features.shape[0], np.nan, dtype=np.float32)

    if np.sum(valid_mask) > 10:
        model = IsolationForest(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(flat_features[valid_mask])
        # decision_function returns negative values for anomalies (lower is more anomalous)
        # Invert so higher score represents higher anomaly / prospective signature
        raw_scores = -model.decision_function(flat_features[valid_mask])
        s_min = raw_scores.min()
        s_max = raw_scores.max()
        if s_max > s_min:
            scaled_scores = (raw_scores - s_min) / (s_max - s_min)
        else:
            scaled_scores = np.full_like(raw_scores, 0.5)
        anomaly_map[valid_mask] = scaled_scores.astype(np.float32)
    elif np.sum(valid_mask) > 0:
        anomaly_map[valid_mask] = 0.5

    return anomaly_map.reshape(shape)


def run_modeling(features_ds: xr.Dataset, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Execute prospectivity modeling pipeline and export result GeoTIFFs."""
    first_var = list(features_ds.data_vars.keys())[0]
    ref_da = features_ds[first_var]

    weights = cfg.get("modeling", {}).get("feature_weights", None)
    knowledge_score = compute_knowledge_driven_score(features_ds, weights=weights)
    anomaly_score = compute_anomaly_score(
        features_ds,
        n_estimators=cfg.get("modeling", {}).get("iforest_estimators", 100),
        random_state=cfg.get("modeling", {}).get("random_state", 42),
    )

    # Consensus score combines knowledge and anomaly indicators
    consensus_score = np.nanmean(np.stack([knowledge_score, anomaly_score], axis=0), axis=0)
    valid = ~np.isnan(knowledge_score) | ~np.isnan(anomaly_score)
    consensus_score = np.where(valid, consensus_score, np.nan).astype(np.float32)

    model_maps = {
        "knowledge": knowledge_score,
        "anomaly": anomaly_score,
        "consensus": consensus_score,
    }

    processed_paths = cfg.get("paths", {}).get("processed", {})
    if "knowledge_score" in processed_paths:
        _save_raster(knowledge_score, ref_da, processed_paths["knowledge_score"])
    if "anomaly_score" in processed_paths:
        _save_raster(anomaly_score, ref_da, processed_paths["anomaly_score"])
    if "consensus_score" in processed_paths:
        _save_raster(consensus_score, ref_da, processed_paths["consensus_score"])

    return model_maps
