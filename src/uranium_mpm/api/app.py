"""FastAPI server for Uranium Mineral Prospectivity Maps & Heatmaps."""

from pathlib import Path
import os
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import rasterio

from uranium_mpm.config import load_config
from uranium_mpm.mapping.render import (
    get_layer_bounds_wgs84,
    render_score_to_rgba_png,
    sample_value_at_coord,
)

app = FastAPI(
    title="Service de cartes du potentiel uranifère à Madagascar",
    description="Service de cartographie du potentiel minéral fondée sur des indicateurs et la détection d'anomalies.",
    version="0.1.0",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

cfg: Dict[str, Any] = load_config()
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

LAYER_MAP = {
    "knowledge": "knowledge_tif",
    "anomaly": "anomaly_tif",
    "consensus": "consensus_tif",
    "coverage": "coverage_tif",
}

DISCLAIMER = (
    "Repérage préliminaire de zones peu explorées, fondé sur des indicateurs structuraux, "
    "géophysiques et multispectraux issus de données ouvertes. Aucune donnée radiométrique, "
    "analyse géochimique directe ni étiquette de gisement de référence n'a été utilisée."
)


@app.get("/", include_in_schema=False)
def map_view() -> FileResponse:
    """Serve the interactive map interface."""
    return FileResponse(WEB_DIR / "index.html")


def _get_tif_path(layer: str) -> Path:
    if layer not in LAYER_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Couche inconnue « {layer} ». Valeurs possibles : {list(LAYER_MAP.keys())}",
        )
    key = LAYER_MAP[layer]
    path = Path(cfg["paths"]["processed"].get(key, f"data/processed/uranium_{layer}.tif"))
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Raster de la couche « {layer} » introuvable à « {path} ». Exécutez d'abord le pipeline.",
        )
    return path


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "uranium-mpm"}


@app.get("/heatmap/{layer}.png")
def get_heatmap_png(
    layer: str,
    min_score: float = Query(0.0, ge=0.0, le=1.0, description="Seuil minimal du score de potentiel"),
    colormap: str = Query("turbo", description="Nom de la palette Matplotlib (par exemple turbo, inferno)"),
):
    tif_path = _get_tif_path(layer)
    png_bytes = render_score_to_rgba_png(tif_path, colormap_name=colormap, min_score=min_score)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/heatmap/{layer}/meta")
def get_layer_metadata(layer: str) -> Dict[str, Any]:
    tif_path = _get_tif_path(layer)
    bounds = get_layer_bounds_wgs84(tif_path)
    return {
        "layer": layer,
        "crs": "EPSG:4326",
        "bounds": bounds,
        "format": "RGBA PNG",
        "description": f"Potentiel uranifère à Madagascar [{layer}]",
        "model_type": "label_free_proxy_screening",
        "disclaimer": DISCLAIMER,
    }


@app.get("/query")
def query_point(
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude WGS84"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude WGS84"),
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "coordinates": {"lat": lat, "lon": lon},
        "scores": {},
        "data_coverage": None,
        "missing_layers": [],
        "model_type": "label_free_proxy_screening",
        "disclaimer": DISCLAIMER,
    }

    # Sample core prospectivity scores
    for layer_name in ["knowledge", "anomaly", "consensus"]:
        try:
            tif_p = _get_tif_path(layer_name)
            score = sample_value_at_coord(tif_p, lat, lon)
            result["scores"][layer_name] = round(score, 4) if score is not None else None
        except HTTPException:
            result["scores"][layer_name] = None

    # Sample data coverage if available
    try:
        cov_p = _get_tif_path("coverage")
        cov_val = sample_value_at_coord(cov_p, lat, lon)
        if cov_val is not None:
            result["data_coverage"] = round(float(cov_val), 4)
    except HTTPException:
        pass

    # Inspect missing feature layers from feature stack if present
    feat_stack_path = Path(cfg["paths"]["processed"]["feature_stack"])
    if result["data_coverage"] is None and feat_stack_path.exists():
        try:
            import pyproj
            import xarray as xr

            ds_feat = xr.open_dataset(feat_stack_path)
            target_crs = ds_feat.rio.crs or cfg["crs"]["metric"]
            transformer = pyproj.Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
            px, py = transformer.transform(lon, lat)

            missing: List[str] = []
            for v in ds_feat.data_vars:
                if v == "valid_land_mask":
                    continue
                try:
                    val = float(ds_feat[v].sel(x=px, y=py, method="nearest").values)
                    if np.isnan(val):
                        missing.append(v)
                except Exception:
                    pass
            result["missing_layers"] = missing
            if result["data_coverage"] is None:
                total_vars = len([v for v in ds_feat.data_vars if v != "valid_land_mask"])
                if total_vars > 0:
                    result["data_coverage"] = round(1.0 - (len(missing) / total_vars), 4)
        except Exception:
            pass

    return result
