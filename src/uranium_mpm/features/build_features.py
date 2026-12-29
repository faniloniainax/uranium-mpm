"""Feature extraction and engineering for Uranium Prospectivity Mapping."""

from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.ndimage import gaussian_filter, laplace, sobel
import xarray as xr


def compute_gradient_magnitude(arr: np.ndarray, cell_size: float = 1000.0) -> np.ndarray:
    """Compute horizontal gradient magnitude (HGM) via Sobel operators."""
    valid_mask = ~np.isnan(arr)
    filled = np.nan_to_num(arr, nan=float(np.nanmedian(arr) if np.any(valid_mask) else 0.0))
    gx = sobel(filled, axis=1) / (8.0 * cell_size)
    gy = sobel(filled, axis=0) / (8.0 * cell_size)
    hgm = np.sqrt(gx**2 + gy**2)
    hgm[~valid_mask] = np.nan
    return hgm.astype(np.float32)


def compute_dem_curvature(dem: np.ndarray) -> np.ndarray:
    """Laplacian second derivative proxy for topographic profile/plan curvature."""
    valid_mask = ~np.isnan(dem)
    filled = np.nan_to_num(dem, nan=float(np.nanmedian(dem) if np.any(valid_mask) else 0.0))
    curv = laplace(filled)
    curv[~valid_mask] = np.nan
    return curv.astype(np.float32)


def compute_lineament_density(dem: np.ndarray, cell_size: float = 1000.0, sigma: float = 2.0) -> np.ndarray:
    """Gaussian-smoothed structural edge magnitude as proxy for fault/lineament density."""
    valid_mask = ~np.isnan(dem)
    filled = np.nan_to_num(dem, nan=float(np.nanmedian(dem) if np.any(valid_mask) else 0.0))
    smoothed = gaussian_filter(filled, sigma=sigma)
    gx = sobel(smoothed, axis=1) / (8.0 * cell_size)
    gy = sobel(smoothed, axis=0) / (8.0 * cell_size)
    density = np.sqrt(gx**2 + gy**2)
    density[~valid_mask] = np.nan
    return density.astype(np.float32)


def compute_trap_proxy(dem: np.ndarray, slope: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Topographic concavity and low-slope basin trap proxy for supergene / roll-front uranium."""
    valid_mask = ~np.isnan(dem)
    filled = np.nan_to_num(dem, nan=float(np.nanmedian(dem) if np.any(valid_mask) else 0.0))
    regional_trend = gaussian_filter(filled, sigma=sigma)
    residual = regional_trend - filled  # Positive = local depression / basin
    max_slope = np.nanpercentile(slope, 98) if np.any(valid_mask) else 1.0
    slope_factor = np.clip(1.0 - (slope / max(max_slope, 1e-4)), 0.0, 1.0)
    trap = residual * slope_factor
    trap[~valid_mask] = np.nan
    return trap.astype(np.float32)


def robust_percentile_scale(arr: np.ndarray, p_min: float = 2.0, p_max: float = 98.0) -> np.ndarray:
    """Scale raster to [0, 1] clipping outliers using percentiles."""
    valid_mask = ~np.isnan(arr)
    if not np.any(valid_mask):
        return arr
    low = float(np.nanpercentile(arr, p_min))
    high = float(np.nanpercentile(arr, p_max))
    clipped = np.clip(arr, low, high)
    span = high - low
    if span <= 1e-8:
        scaled = np.zeros_like(arr, dtype=np.float32)
    else:
        scaled = ((clipped - low) / span).astype(np.float32)
    scaled[~valid_mask] = np.nan
    return scaled


def build_all_features(ds: xr.Dataset, cfg: Dict[str, Any]) -> xr.Dataset:
    """Build all structural, geophysical, and spectral indicator features normalized to [0, 1]."""
    cell_size = float(cfg["grid"]["resolution"])
    features: Dict[str, xr.DataArray] = {}

    template = ds["dem"]

    # DEM features
    dem = ds["dem"].values
    slope = compute_gradient_magnitude(dem, cell_size=cell_size)
    curvature = compute_dem_curvature(dem)
    lineaments = compute_lineament_density(dem, cell_size=cell_size, sigma=2.5)
    trap = compute_trap_proxy(dem, slope, sigma=5.0)

    features["dem_slope"] = xr.DataArray(robust_percentile_scale(slope), coords=template.coords, dims=template.dims)
    features["dem_curvature"] = xr.DataArray(robust_percentile_scale(curvature), coords=template.coords, dims=template.dims)
    features["dem_lineaments"] = xr.DataArray(robust_percentile_scale(lineaments), coords=template.coords, dims=template.dims)
    features["dem_trap"] = xr.DataArray(robust_percentile_scale(trap), coords=template.coords, dims=template.dims)

    # Gravity features
    bg = ds["gravity_bouguer"].values if "gravity_bouguer" in ds else np.zeros_like(dem)
    fa = ds["gravity_freeair"].values if "gravity_freeair" in ds else np.zeros_like(dem)

    bg_hgm = compute_gradient_magnitude(bg, cell_size=cell_size)
    features["grav_bouguer_hgm"] = xr.DataArray(robust_percentile_scale(bg_hgm), coords=template.coords, dims=template.dims)

    # Contrast: Bouguer minus Free-air
    contrast = bg - fa
    features["grav_contrast"] = xr.DataArray(robust_percentile_scale(contrast.astype(np.float32)), coords=template.coords, dims=template.dims)

    # Magnetics features
    mag_key = "magnetics_1" if "magnetics_1" in ds else (
        list(filter(lambda k: "mag" in k, ds.keys()))[0] if any("mag" in k for k in ds.keys()) else None
    )
    if mag_key:
        mag = ds[mag_key].values
        features["mag_anomaly"] = xr.DataArray(robust_percentile_scale(mag.astype(np.float32)), coords=template.coords, dims=template.dims)
        mag_hgm = compute_gradient_magnitude(mag, cell_size=cell_size)
        features["mag_hgm"] = xr.DataArray(robust_percentile_scale(mag_hgm), coords=template.coords, dims=template.dims)
    else:
        features["mag_anomaly"] = xr.zeros_like(template)
        features["mag_hgm"] = xr.zeros_like(template)

    # Alteration features
    p_min, p_max = cfg.get("alteration", {}).get("percentiles", [2.0, 98.0])
    alt_keys = [k for k in ds.keys() if k.startswith("alteration_")]
    if len(alt_keys) >= 2:
        features["alt_clay"] = xr.DataArray(
            robust_percentile_scale(ds[alt_keys[0]].values, p_min, p_max),
            coords=template.coords,
            dims=template.dims,
        )
        features["alt_ferric"] = xr.DataArray(
            robust_percentile_scale(ds[alt_keys[1]].values, p_min, p_max),
            coords=template.coords,
            dims=template.dims,
        )
    elif len(alt_keys) == 1:
        scaled = robust_percentile_scale(ds[alt_keys[0]].values, p_min, p_max)
        features["alt_clay"] = xr.DataArray(scaled, coords=template.coords, dims=template.dims)
        features["alt_ferric"] = xr.DataArray(scaled, coords=template.coords, dims=template.dims)
    else:
        features["alt_clay"] = xr.zeros_like(template)
        features["alt_ferric"] = xr.zeros_like(template)

    # Preserve CRS
    feature_ds = xr.Dataset(features)
    for k in feature_ds.data_vars:
        feature_ds[k].rio.write_crs(template.rio.crs, inplace=True)

    out_file = Path(cfg["paths"]["processed"]["feature_stack"])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    feature_ds.to_netcdf(out_file)
    return feature_ds
