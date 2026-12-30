#!/usr/bin/env python3
"""Create a self-contained Hugging Face release bundle for the Madagascar maps."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parent.parent
MODEL_FILES = (
    Path("models/anomaly_pipeline.joblib"),
    Path("models/mask_stats.json"),
)
PREDICTION_FILES = (
    Path("data/processed/uranium_mpm_score.tif"),
    Path("data/processed/uranium_anomaly_score.tif"),
    Path("data/processed/uranium_consensus.tif"),
    Path("data/processed/data_coverage.tif"),
)
REPORT_FILES = (
    Path("reports/feature_stack_audit.png"),
    Path("reports/feature_diagnostics.png"),
    Path("reports/madagascar_uranium_mpm.png"),
)

MODEL_CARD = """---
tags:
- geospatial
- uranium-prospectivity
- madagascar
---

# Cartographie du potentiel uranifère à Madagascar

Ce dépôt contient un paquet prêt à publier pour le projet de repérage du potentiel uranifère à Madagascar.

Le paquet comprend le pipeline de détection d'anomalies ajusté, ses statistiques, la configuration des scores et quatre couches GeoTIFF déjà calculées. Lorsque `HF_MODEL_REPO` est défini, l'API charge les couches GeoTIFF de ce paquet.

Les scores servent au repérage. Ce ne sont pas des probabilités et ils ne prouvent pas la présence d'uranium. Le projet ne dispose pas de mesures radiométriques, d'analyses géochimiques directes ni d'inventaire de gisements pour un entraînement supervisé. Les cartes couvrent la zone d'étude configurée à Madagascar et ne calculent pas de scores pour de nouvelles zones.

## Contenu du paquet

- `models/anomaly_pipeline.joblib`: pipeline ajusté avec mise à l'échelle, ACP et Isolation Forest
- `models/mask_stats.json`: statistiques des indicateurs et du masque terrestre
- `predictions/`: couches GeoTIFF des scores de connaissance, d'anomalie, de consensus et de couverture des données, en WGS84
- `configs/default.yaml`: poids des scores et réglages du modèle
- `manifest.json`: version du paquet et liste des couches

Le pipeline d'anomalies est non supervisé. Son score signale les combinaisons peu courantes d'indicateurs. Les cartes de connaissance et de consensus sont des résultats déjà calculés par le pipeline du projet.

## Rapports visuels

### Contrôle de la couverture des indicateurs

Cette figure montre la couverture spatiale de chaque indicateur et du masque terrestre. Elle aide à repérer les couches qui couvrent une petite partie de la zone d'étude.

![Couverture spatiale des indicateurs](assets/feature_stack_audit.png)

### Diagnostics des indicateurs

Cette figure présente les relations entre les indicateurs, la distribution de leurs valeurs et la surface qui dépasse différents seuils. Elle sert à examiner les données avant d'interpréter les cartes de scores.

![Diagnostics des indicateurs](assets/feature_diagnostics.png)

### Cartes des scores

Cette figure compare le score fondé sur les connaissances, le score d'anomalie et le score de consensus pour Madagascar. Les histogrammes sous les cartes montrent la répartition des scores.

![Cartes des scores à Madagascar](assets/madagascar_uranium_mpm.png)

Pour créer les fichiers à téléverser, lancez `python scripts/package_hf_model.py`. Téléversez `README.md`, `uranium-mpm-bundle.zip` et le dossier `assets` dans un dépôt Hugging Face de type Model.
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_bundle(output_dir: Path) -> tuple[Path, Path]:
    required = MODEL_FILES + PREDICTION_FILES + REPORT_FILES + (Path("configs/default.yaml"),)
    missing = [str(path) for path in required if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError("Required release files are missing: " + ", ".join(missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / "uranium-mpm-bundle.zip"
    manifest = {
        "artifact_type": "madagascar_prospectivity_release",
        "artifact_version": "1.0.0",
        "study_area": "Madagascar",
        "crs": "EPSG:4326",
        "model": "StandardScaler + PCA + IsolationForest",
        "training_type": "unsupervised",
        "prediction_scope": "Precomputed maps for the configured Madagascar study area",
        "supervised_deposit_labels_used": False,
        "layers": {
            "knowledge": "predictions/uranium_mpm_score.tif",
            "anomaly": "predictions/uranium_anomaly_score.tif",
            "consensus": "predictions/uranium_consensus.tif",
            "coverage": "predictions/data_coverage.tif",
        },
        "sha256": {},
    }

    archive_files = [*MODEL_FILES, *PREDICTION_FILES, *REPORT_FILES, Path("configs/default.yaml")]
    archive_names = {
        Path("models/anomaly_pipeline.joblib"): "models/anomaly_pipeline.joblib",
        Path("models/mask_stats.json"): "models/mask_stats.json",
        Path("configs/default.yaml"): "configs/default.yaml",
        Path("data/processed/uranium_mpm_score.tif"): "predictions/uranium_mpm_score.tif",
        Path("data/processed/uranium_anomaly_score.tif"): "predictions/uranium_anomaly_score.tif",
        Path("data/processed/uranium_consensus.tif"): "predictions/uranium_consensus.tif",
        Path("data/processed/data_coverage.tif"): "predictions/data_coverage.tif",
        Path("reports/feature_stack_audit.png"): "assets/feature_stack_audit.png",
        Path("reports/feature_diagnostics.png"): "assets/feature_diagnostics.png",
        Path("reports/madagascar_uranium_mpm.png"): "assets/madagascar_uranium_mpm.png",
    }

    for path in archive_files:
        manifest["sha256"][archive_names[path]] = sha256_file(ROOT / path)

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        for path in archive_files:
            archive.write(ROOT / path, archive_names[path])

    card_path = output_dir / "README.md"
    card_path.write_text(MODEL_CARD, encoding="utf-8")
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for source in REPORT_FILES:
        shutil.copy2(ROOT / source, assets_dir / source.name)
    return bundle_path, card_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package model files and prediction maps for Hugging Face Hub")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist/uranium-mpm-hf"),
        help="Output directory for the bundle and model card",
    )
    args = parser.parse_args()
    bundle_path, card_path = build_bundle(args.output_dir)
    print(f"Bundle created: {bundle_path}")
    print(f"Model card created: {card_path}")


if __name__ == "__main__":
    main()
