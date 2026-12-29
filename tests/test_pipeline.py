"""Unit and integration tests for Uranium MPM pipeline components."""

import io
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import rasterio
from rasterio.transform import from_bounds
from starlette.testclient import TestClient
import xarray as xr

from uranium_mpm.api.app import app
from uranium_mpm.config import load_config
from uranium_mpm.data.ingest import (
    create_or_load_master_grid,
    interpolate_gdf_to_grid,
    parse_icgem_gdf,
)
from uranium_mpm.evaluation.validate import compute_prediction_area_stats
from uranium_mpm.features.build_features import (
    build_all_features,
    compute_gradient_magnitude,
    robust_percentile_scale,
)
from uranium_mpm.mapping.render import (
    get_layer_bounds_wgs84,
    render_score_to_rgba_png,
    sample_value_at_coord,
)
from uranium_mpm.models.prospectivity import (
    build_knowledge_overlay,
    export_geotiff_wgs84,
    fit_unsupervised_anomaly,
    run_modeling,
)


def test_parse_icgem_gdf(tmp_path: Path):
    sample_gdf = tmp_path / "sample.gdf"
    sample_gdf.write_text(
        "model_name EIGEN-6C4\n"
        "radius 6378137.0\n"
        "attributes lat lon gravity_anomaly\n"
        "end_of_head\n"
        "-20.0 45.0 12.34\n"
        "-21.0 46.0 -5.67\n"
        "-22.0 47.0 8.90\n"
    )
    df = parse_icgem_gdf(sample_gdf)
    assert len(df) == 3
    assert "latitude" in df.columns or "lat" in df.columns
    assert "longitude" in df.columns or "lon" in df.columns
    assert "value" in df.columns or "gravity_anomaly" in df.columns
    assert np.isclose(df.iloc[0]["value"], 12.34)


def test_features_and_score_bounds(tmp_path: Path):
    # Create synthetic master grid
    x = np.linspace(400000, 420000, 20)
    y = np.linspace(7500000, 7520000, 20)
    dem_arr = np.random.uniform(100, 1000, (20, 20)).astype(np.float32)
    dem_arr[0, :] = np.nan  # boundary nodata
    dem_arr[:, 0] = np.nan

    da_dem = xr.DataArray(dem_arr, coords={"y": y, "x": x}, dims=["y", "x"], name="dem")
    da_dem.rio.write_crs("EPSG:32738", inplace=True)

    land_mask = ~np.isnan(dem_arr)
    da_mask = xr.DataArray(land_mask.astype(np.uint8), coords={"y": y, "x": x}, dims=["y", "x"], name="land_mask")

    ds = xr.Dataset({
        "dem": da_dem,
        "land_mask": da_mask,
        "gravity_bouguer": xr.full_like(da_dem, 20.0),
        "gravity_freeair": xr.full_like(da_dem, 10.0),
        "magnetics_1": xr.full_like(da_dem, 150.0),
        "alteration_1": xr.full_like(da_dem, 0.4),
        "alteration_2": xr.full_like(da_dem, 0.6),
    })

    cfg = load_config()
    cfg["paths"]["processed"]["feature_stack"] = str(tmp_path / "features.nc")
    cfg["paths"]["models"]["mask_stats"] = str(tmp_path / "mask_stats.json")
    cfg["paths"]["models"]["anomaly_model"] = str(tmp_path / "anomaly_model.joblib")
    features_ds = build_all_features(ds, cfg)

    assert "dem_slope" in features_ds
    assert "dem_curvature" in features_ds
    assert "grav_bouguer_hgm" in features_ds
    assert "mag_hgm" in features_ds
    assert "valid_land_mask" in features_ds

    # Boundary cells should be cleanly masked, not explosive edge gradients
    assert np.isnan(features_ds["dem_slope"].values[0, 0])

    # Test knowledge overlay
    k_map = build_knowledge_overlay(features_ds, cfg["weights"], land_mask=features_ds["valid_land_mask"].values > 0)
    valid_k = k_map[~np.isnan(k_map)]
    assert len(valid_k) > 0
    assert np.all((valid_k >= 0.0) & (valid_k <= 1.0))

    # Test unsupervised branch
    cfg["unsupervised"]["n_estimators"] = 10
    cfg["unsupervised"]["pca_components"] = 2
    anom_map, _ = fit_unsupervised_anomaly(
        features_ds, cfg, land_mask=features_ds["valid_land_mask"].values > 0
    )
    valid_a = anom_map[~np.isnan(anom_map)]
    assert len(valid_a) > 0
    assert np.all((valid_a >= 0.0) & (valid_a <= 1.0))
    # Outer nodata border cells must remain NaN
    assert np.isnan(anom_map[0, 0])

    # Verify mask_stats.json was created
    assert Path(cfg["paths"]["models"]["mask_stats"]).exists()

    # Test stats
    stats = compute_prediction_area_stats(k_map)
    assert "area_pct_gt_0_6" in stats
    assert 0.0 <= stats["area_pct_gt_0_6"] <= 100.0


def test_png_render_and_alpha_transparency(tmp_path: Path):
    tif_path = tmp_path / "test_score.tif"
    arr = np.array([
        [0.1, 0.5, np.nan],
        [0.8, 0.9, 0.2],
    ], dtype=np.float32)

    transform = from_bounds(45.0, -20.0, 47.0, -18.0, 3, 2)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=2,
        width=3,
        count=1,
        dtype=np.float32,
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)

    png_bytes = render_score_to_rgba_png(tif_path, min_score=0.4)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.mode == "RGBA"
    rgba_arr = np.array(img)

    # NaN pixel at (0, 2) must have alpha 0
    assert rgba_arr[0, 2, 3] == 0
    # Score 0.1 (< min_score 0.4) at (0, 0) must have alpha 0
    assert rgba_arr[0, 0, 3] == 0
    # Score 0.8 at (1, 0) must have full alpha 255
    assert rgba_arr[1, 0, 3] == 255

    # Bounds check
    bounds = get_layer_bounds_wgs84(tif_path)
    assert bounds == [[-20.0, 45.0], [-18.0, 47.0]]

    # Sample query
    val = sample_value_at_coord(tif_path, lat=-19.5, lon=45.5)
    assert val is not None
    assert np.isclose(val, 0.8)


def test_api_endpoints(tmp_path: Path, monkeypatch):
    tif_path = tmp_path / "test_api_consensus.tif"
    arr = np.array([[0.85, 0.2], [np.nan, 0.65]], dtype=np.float32)
    transform = from_bounds(45.0, -20.0, 47.0, -18.0, 2, 2)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype=np.float32,
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)

    from uranium_mpm.api import app as api_module
    monkeypatch.setitem(api_module.cfg["paths"]["processed"], "consensus_tif", str(tif_path))

    client = TestClient(app)

    # 1. /health
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    # 2. /heatmap/{layer}/meta
    resp = client.get("/heatmap/consensus/meta")
    assert resp.status_code == 200
    meta = resp.json()
    assert meta["crs"] == "EPSG:4326"
    assert "bounds" in meta

    # 3. /heatmap/{layer}.png
    resp = client.get("/heatmap/consensus.png?min_score=0.5")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"

    # 4. /query
    resp = client.get("/query?lat=-18.5&lon=45.5")
    assert resp.status_code == 200
    q = resp.json()
    assert "scores" in q
    assert q["scores"]["consensus"] == 0.85
