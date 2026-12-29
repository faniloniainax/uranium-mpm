"""RGBA PNG and spatial heatmap rendering for web display and API queries."""

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import rasterio


def get_layer_bounds_wgs84(tif_path: str | Path) -> List[List[float]]:
    """Return Leaflet/MapLibre compatible bounding box [[south, west], [north, east]]."""
    with rasterio.open(tif_path) as src:
        bounds = src.bounds
        # WGS84: [[min_lat, min_lon], [max_lat, max_lon]]
        return [[bounds.bottom, bounds.left], [bounds.top, bounds.right]]


def render_score_to_rgba_png(
    tif_path: str | Path,
    colormap_name: str = "turbo",
    min_score: float = 0.0,
) -> bytes:
    """Render prospectivity score GeoTIFF into an RGBA PNG with transparent nodata."""
    path = Path(tif_path)
    if not path.exists():
        raise FileNotFoundError(f"Layer GeoTIFF does not exist: {path}")

    with rasterio.open(path) as src:
        data = src.read(1)

    # Nodata and min_score threshold mask
    nan_mask = np.isnan(data)
    below_thresh = data < min_score

    # Normalize values to [0, 1] for colormap
    norm_data = np.clip(data, 0.0, 1.0)
    cmap = mpl.colormaps.get_cmap(colormap_name)
    rgba = cmap(norm_data)  # shape (H, W, 4), values 0..1

    # Alpha channel
    alpha = rgba[..., 3]
    alpha[nan_mask | below_thresh] = 0.0
    rgba[..., 3] = alpha

    # Convert to 8-bit uint8 image
    img_uint8 = (rgba * 255).astype(np.uint8)
    img = Image.fromarray(img_uint8, mode="RGBA")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def sample_value_at_coord(tif_path: str | Path, lat: float, lon: float) -> Optional[float]:
    """Sample prospectivity score at (lat, lon) in WGS84."""
    path = Path(tif_path)
    if not path.exists():
        return None

    with rasterio.open(path) as src:
        bounds = src.bounds
        if not (bounds.left <= lon <= bounds.right and bounds.bottom <= lat <= bounds.top):
            return None
        row, col = src.index(lon, lat)
        val = src.read(1)[row, col]
        if np.isnan(val):
            return None
        return float(val)
