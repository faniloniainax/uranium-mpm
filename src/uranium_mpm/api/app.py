"""FastAPI server for Uranium Mineral Prospectivity Maps & Heatmaps."""

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from uranium_mpm.config import load_config
from uranium_mpm.mapping.render import (
    get_layer_bounds_wgs84,
    render_score_to_rgba_png,
    sample_value_at_coord,
)

app = FastAPI(
    title="Madagascar Uranium MPM Heatmap Service",
    description="Knowledge-driven and unsupervised mineral prospectivity mapping service.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cfg: Dict[str, Any] = load_config()

LAYER_MAP = {
    "knowledge": "knowledge_tif",
    "anomaly": "anomaly_tif",
    "consensus": "consensus_tif",
}


def _get_tif_path(layer: str) -> Path:
    if layer not in LAYER_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown layer '{layer}'. Must be one of: {list(LAYER_MAP.keys())}",
        )
    key = LAYER_MAP[layer]
    path = Path(cfg["paths"]["processed"][key])
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Layer '{layer}' raster not found at '{path}'. Run pipeline first.",
        )
    return path


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "uranium-mpm"}


@app.get("/heatmap/{layer}.png")
def get_heatmap_png(
    layer: str,
    min_score: float = Query(0.0, ge=0.0, le=1.0, description="Minimum prospectivity score threshold"),
    colormap: str = Query("turbo", description="Matplotlib colormap name (e.g. turbo, inferno)"),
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
        "description": f"Madagascar Uranium Prospectivity [{layer}]",
    }


@app.get("/query")
def query_point(
    lat: float = Query(..., ge=-90.0, le=90.0, description="WGS84 Latitude"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="WGS84 Longitude"),
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "coordinates": {"lat": lat, "lon": lon},
        "scores": {},
    }
    for layer_name in LAYER_MAP:
        try:
            tif_p = _get_tif_path(layer_name)
            score = sample_value_at_coord(tif_p, lat, lon)
            result["scores"][layer_name] = round(score, 4) if score is not None else None
        except HTTPException:
            result["scores"][layer_name] = None

    return result
