"""Feature extraction, edge-aware gradient calculation, and fuzzy normalization."""

from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, laplace, sobel
import xarray as xr


def compute_gradient_magnitude(
    arr: np.ndarray,
    cell_size: float = 1000.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute horizontal gradient magnitude (HGM) safely without coastline edge bleed."""
    valid_mask = ~np.isnan(arr)
    if mask is not None:
        valid_mask &= mask

    if not np.any(valid_mask):
        return np.full_like(arr, np.nan, dtype=np.float32)

    # Impute missing values with local mean/median to compute interior gradients cleanly
    med = float(np.nanmedian(arr[valid_mask]))
    filled = np.where(valid_mask, arr, med)

    gx = sobel(filled, axis=1) / (8.0 * cell_size)
    gy = sobel(filled, axis=0) / (8.0 * cell_size)
    hgm = np.sqrt(gx**2 + gy**2)

    # Erode valid mask slightly so boundary gradient flare does not enter features
    grad_mask = binary_erosion(valid_mask, iterations=1)
    hgm[~grad_mask] = np.nan
    return hgm.astype(np.float32)


def compute_dem_curvature(dem: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Laplacian proxy for topographic curvature with boundary suppression."""
    valid_mask = ~np.isnan(dem)
    if mask is not None:
        valid_mask &= mask

    if not np.any(valid_mask):
        return np.full_like(dem, np.nan, dtype=np.float32)

    med = float(np.nanmedian(dem[valid_mask]))
    filled = np.where(valid_mask, dem, med)
    curv = laplace(filled)

    curv_mask = binary_erosion(valid_mask, iterations=1)
    curv[~curv_mask] = np.nan
    return curv.astype(np.float32)


def compute_lineament_density(
    dem: np.ndarray,
    cell_size: float = 1000.0,
    sigma: float = 2.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Gaussian-smoothed structural edge magnitude as proxy for fault/lineament density."""
    valid_mask = ~np.isnan(dem)
    if mask is not None:
        valid_mask &= mask

    if not np.any(valid_mask):
        return np.full_like(dem, np.nan, dtype=np.float32)

    med = float(np.nanmedian(dem[valid_mask]))
    filled = np.where(valid_mask, dem, med)
    smoothed = gaussian_filter(filled, sigma=sigma)

    gx = sobel(smoothed, axis=1) / (8.0 * cell_size)
    gy = sobel(smoothed, axis=0) / (8.0 * cell_size)
    density = np.sqrt(gx**2 + gy**2)

    dens_mask = binary_erosion(valid_mask, iterations=2)
    density[~dens_mask] = np.nan
    return density.astype(np.float32)


def compute_trap_proxy(
    dem: np.ndarray,
    slope: np.ndarray,
    sigma: float = 5.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Topographic concavity and low-slope basin trap proxy for uranium accumulation."""
    valid_mask = ~np.isnan(dem) & ~np.isnan(slope)
    if mask is not None:
        valid_mask &= mask

    if not np.any(valid_mask):
        return np.full_like(dem, np.nan, dtype=np.float32)

    med = float(np.nanmedian(dem[valid_mask]))
    filled = np.where(valid_mask, dem, med)
    regional = gaussian_filter(filled, sigma=sigma)
    residual = regional - filled  # Positive = local depression / basin

    p95_slope = float(np.nanpercentile(slope[valid_mask], 95.0))
    slope_factor = np.clip(1.0 - (slope / max(p95_slope, 1e-4)), 0.0, 1.0)
    trap = residual * slope_factor

    trap_mask = binary_erosion(valid_mask, iterations=2)
    trap[~trap_mask] = np.nan
    return trap.astype(np.float32)


def robust_percentile_scale(
    arr: np.ndarray,
    p_min: float = 2.0,
    p_max: float = 98.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Scale raster to [0, 1] clipping outliers using percentiles strictly within valid mask."""
    valid_mask = ~np.isnan(arr)
    if mask is not None:
        valid_mask &= mask

    if not np.any(valid_mask):
        return np.full_like(arr, np.nan, dtype=np.float32)

    valid_vals = arr[valid_mask]
    low = float(np.nanpercentile(valid_vals, p_min))
    high = float(np.nanpercentile(valid_vals, p_max))

    clipped = np.clip(arr, low, high)
    span = high - low
    if span <= 1e-8:
        scaled = np.full_like(arr, 0.5, dtype=np.float32)
    else:
        scaled = ((clipped - low) / span).astype(np.float32)

    scaled[~valid_mask] = np.nan
    return scaled


def build_all_features(ds: xr.Dataset, cfg: Dict[str, Any]) -> xr.Dataset:
    """Build structural, geophysical, and spectral indicator features with clean land masking."""
    cell_size = float(cfg["grid"]["resolution"])
    features: Dict[str, xr.DataArray] = {}
    template = ds["dem"]

    # Retrieve or derive interior land mask
    if "land_mask" in ds:
        land_mask = ds["land_mask"].values > 0
    else:
        land_mask = (~np.isnan(template.values)) & (template.values > cfg.get("masking", {}).get("min_dem_valid_elevation", -50.0))

    # 1. DEM Features
    dem = template.values
    slope = compute_gradient_magnitude(dem, cell_size=cell_size, mask=land_mask)
    curvature = compute_dem_curvature(dem, mask=land_mask)
    lineaments = compute_lineament_density(dem, cell_size=cell_size, sigma=2.5, mask=land_mask)
    trap = compute_trap_proxy(dem, slope, sigma=5.0, mask=land_mask)

    features["dem_slope"] = xr.DataArray(
        robust_percentile_scale(slope, 3.0, 97.0, mask=land_mask),
        coords=template.coords, dims=template.dims,
    )
    features["dem_curvature"] = xr.DataArray(
        robust_percentile_scale(curvature, 3.0, 97.0, mask=land_mask),
        coords=template.coords, dims=template.dims,
    )
    features["dem_lineaments"] = xr.DataArray(
        robust_percentile_scale(lineaments, 3.0, 97.0, mask=land_mask),
        coords=template.coords, dims=template.dims,
    )
    features["dem_trap"] = xr.DataArray(
        robust_percentile_scale(trap, 3.0, 97.0, mask=land_mask),
        coords=template.coords, dims=template.dims,
    )

    # 2. Gravity Features
    bg = ds["gravity_bouguer"].values if "gravity_bouguer" in ds else np.zeros_like(dem)
    fa = ds["gravity_freeair"].values if "gravity_freeair" in ds else np.zeros_like(dem)

    bg_hgm = compute_gradient_magnitude(bg, cell_size=cell_size, mask=land_mask)
    features["grav_bouguer_hgm"] = xr.DataArray(
        robust_percentile_scale(bg_hgm, 3.0, 97.0, mask=land_mask),
        coords=template.coords, dims=template.dims,
    )

    contrast = bg - fa
    features["grav_contrast"] = xr.DataArray(
        robust_percentile_scale(contrast.astype(np.float32), 3.0, 97.0, mask=land_mask),
        coords=template.coords, dims=template.dims,
    )

    # 3. Magnetics Features
    mag_key = "magnetics_1" if "magnetics_1" in ds else (
        list(filter(lambda k: "mag" in k, ds.keys()))[0] if any("mag" in k for k in ds.keys()) else None
    )
    if mag_key:
        mag = ds[mag_key].values
        features["mag_anomaly"] = xr.DataArray(
            robust_percentile_scale(mag.astype(np.float32), 3.0, 97.0, mask=land_mask),
            coords=template.coords, dims=template.dims,
        )
        mag_hgm = compute_gradient_magnitude(mag, cell_size=cell_size, mask=land_mask)
        features["mag_hgm"] = xr.DataArray(
            robust_percentile_scale(mag_hgm, 3.0, 97.0, mask=land_mask),
            coords=template.coords, dims=template.dims,
        )
    else:
        features["mag_anomaly"] = xr.full_like(template, np.nan)
        features["mag_hgm"] = xr.full_like(template, np.nan)

    # 4. Alteration Features
    p_min, p_max = cfg.get("alteration", {}).get("percentiles", [3.0, 97.0])
    alt_keys = [k for k in ds.keys() if k.startswith("alteration_")]
    if len(alt_keys) >= 2:
        features["alt_clay"] = xr.DataArray(
            robust_percentile_scale(ds[alt_keys[0]].values, p_min, p_max, mask=land_mask),
            coords=template.coords, dims=template.dims,
        )
        features["alt_ferric"] = xr.DataArray(
            robust_percentile_scale(ds[alt_keys[1]].values, p_min, p_max, mask=land_mask),
            coords=template.coords, dims=template.dims,
        )
    elif len(alt_keys) == 1:
        scaled = robust_percentile_scale(ds[alt_keys[0]].values, p_min, p_max, mask=land_mask)
        features["alt_clay"] = xr.DataArray(scaled, coords=template.coords, dims=template.dims)
        features["alt_ferric"] = xr.DataArray(scaled, coords=template.coords, dims=template.dims)
    else:
        features["alt_clay"] = xr.full_like(template, np.nan)
        features["alt_ferric"] = xr.full_like(template, np.nan)

    # 5. Save unified valid land mask alongside features
    # Intersection of DEM valid mask and geophysical layers
    valid_intersection = land_mask.copy()
    for feat_name in ["dem_slope", "grav_bouguer_hgm", "mag_hgm"]:
        if feat_name in features:
            valid_intersection &= ~np.isnan(features[feat_name].values)

    features["valid_land_mask"] = xr.DataArray(
        valid_intersection.astype(np.uint8),
        coords=template.coords,
        dims=template.dims,
    )

    feature_ds = xr.Dataset(features)
    for k in feature_ds.data_vars:
        feature_ds[k].rio.write_crs(template.rio.crs, inplace=True)

    out_file = Path(cfg["paths"]["processed"]["feature_stack"])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    feature_ds.to_netcdf(out_file)
    return feature_ds
