#!/usr/bin/env python3
"""Build a static GitHub Pages site from a public Hugging Face model bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

import numpy as np
import rasterio

from uranium_mpm.mapping.render import render_score_to_rgba_png


ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "src/uranium_mpm/web"
LAYER_FILES = {
    "knowledge": "predictions/uranium_mpm_score.tif",
    "anomaly": "predictions/uranium_anomaly_score.tif",
    "consensus": "predictions/uranium_consensus.tif",
    "coverage": "predictions/data_coverage.tif",
}


def download_bundle(repo_id: str, revision: str, destination: Path) -> None:
    url = (
        f"https://huggingface.co/{quote(repo_id, safe='/')}/resolve/"
        f"{quote(revision, safe='')}/uranium-mpm-bundle.zip"
    )
    try:
        with urlopen(url, timeout=90) as response, destination.open("wb") as output:
            shutil.copyfileobj(response, output)
    except Exception as exc:
        raise RuntimeError(
            "Impossible de télécharger le paquet public Hugging Face. "
            "Vérifiez HF_MODEL_REPO, HF_MODEL_REVISION et l'accès public au dépôt."
        ) from exc


def build_site(repo_id: str, revision: str, output_dir: Path, bundle_path: Path | None = None) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(WEB_DIR, output_dir)
    index_path = output_dir / "index.html"
    index_html = index_path.read_text(encoding="utf-8")
    index_html = index_html.replace('data-static-site="false"', 'data-static-site="true"')
    build_id = os.getenv("GITHUB_SHA", "dev")[:12]
    index_html = index_html.replace(
        '<script src="./static/map.js"></script>',
        f'<script src="./static/map.js?v={build_id}"></script>',
    )
    index_path.write_text(index_html, encoding="utf-8")

    data_dir = output_dir / "site-data"
    data_dir.mkdir(parents=True)
    layer_index = {"source": f"https://huggingface.co/{repo_id}", "revision": revision, "layers": {}}

    with tempfile.TemporaryDirectory(prefix="uranium-mpm-pages-") as temp_dir:
        active_bundle = bundle_path
        if active_bundle is None:
            active_bundle = Path(temp_dir) / "uranium-mpm-bundle.zip"
            download_bundle(repo_id, revision, active_bundle)
        with zipfile.ZipFile(active_bundle) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            checksums = manifest.get("sha256", {})
            for name, member in LAYER_FILES.items():
                content = archive.read(member)
                expected = checksums.get(member)
                if not expected or hashlib.sha256(content).hexdigest() != expected:
                    raise RuntimeError(f"La vérification du fichier {member} a échoué.")

                tif_path = Path(temp_dir) / f"{name}.tif"
                tif_path.write_bytes(content)
                with rasterio.open(tif_path) as raster:
                    if raster.crs is None or raster.crs.to_epsg() != 4326:
                        raise RuntimeError(f"La couche {member} n'est pas en EPSG:4326.")
                    bounds = raster.bounds
                    values = raster.read(1).astype("<f4", copy=False)
                    width = raster.width
                    height = raster.height

                image_path = data_dir / f"{name}.png"
                image_path.write_bytes(render_score_to_rgba_png(tif_path))
                values_path = data_dir / f"{name}.f32"
                values_path.write_bytes(values.tobytes(order="C"))
                layer_index["layers"][name] = {
                    "bounds": [[float(bounds.bottom), float(bounds.left)], [float(bounds.top), float(bounds.right)]],
                    "width": width,
                    "height": height,
                    "image": f"site-data/{name}.png",
                    "values": f"site-data/{name}.f32",
                }

    (data_dir / "layers.json").write_text(json.dumps(layer_index, indent=2) + "\n", encoding="utf-8")
    docs_dir = output_dir / "docs"
    docs_dir.mkdir()
    docs_dir.joinpath("index.html").write_text(
        """<!doctype html>
<html lang=\"fr\">
<head>
  <meta charset=\"utf-8\">
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
  <title>Documentation - Uranium MPM</title>
  <style>body{max-width:760px;margin:50px auto;padding:0 20px;font:16px/1.6 system-ui,sans-serif;color:#18312a}a{color:#16704f}code{background:#f1f4f1;padding:2px 5px;border-radius:4px}</style>
</head>
<body>
  <p><a href=\"../\">Retour à la carte</a></p>
  <h1>Documentation de la carte</h1>
  <p>Cette page GitHub Pages est un site statique. Elle affiche les cartes pré calculées du dépôt Hugging Face et lit les scores des pixels dans le navigateur. Aucun serveur FastAPI n'est requis pour consulter cette carte.</p>
  <h2>Couches disponibles</h2>
  <ul>
    <li><strong>Connaissances</strong>: score pondéré calculé à partir des indicateurs configurés.</li>
    <li><strong>Anomalie</strong>: repérage des combinaisons d'indicateurs peu courantes.</li>
    <li><strong>Consensus</strong>: combinaison des deux scores précédents.</li>
    <li><strong>Couverture</strong>: part des indicateurs disponibles par pixel.</li>
  </ul>
  <p>Les scores ne sont pas des probabilités et ne prouvent pas la présence d'uranium. Les cartes couvrent Madagascar et ne produisent pas de résultats pour de nouvelles zones.</p>
  <p>Le dépôt de données utilisé par cette publication est <a id=\"model-link\">Hugging Face</a>.</p>
  <script>fetch('../site-data/layers.json').then(r=>r.json()).then(d=>{document.querySelector('#model-link').href=d.source;});</script>
</body>
</html>
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the static map site for GitHub Pages")
    parser.add_argument("--output-dir", type=Path, default=Path("dist/uranium-mpm-pages"))
    parser.add_argument("--repo", default=os.getenv("HF_MODEL_REPO", ""))
    parser.add_argument("--revision", default=os.getenv("HF_MODEL_REVISION", "main"))
    parser.add_argument("--bundle", type=Path, help="Use a local bundle instead of downloading from Hugging Face")
    args = parser.parse_args()
    if not args.repo.strip() and args.bundle is None:
        parser.error("Provide --repo or set HF_MODEL_REPO to a public Hugging Face model repository.")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    build_site(args.repo.strip() or "local", args.revision.strip() or "main", output_dir, args.bundle)
    print(f"Static site created: {output_dir}")


if __name__ == "__main__":
    main()
