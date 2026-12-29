#!/usr/bin/env python3
"""Run the end-to-end Uranium MPM processing pipeline."""

import argparse
import sys
from pathlib import Path

# Add src to pythonpath
src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from uranium_mpm.config import load_config
from uranium_mpm.data.ingest import ingest_all
from uranium_mpm.evaluation.validate import (
    compute_prediction_area_stats,
    generate_diagnostics_plot,
    generate_feature_stack_audit,
    generate_summary_maps,
)
from uranium_mpm.features.build_features import build_all_features
from uranium_mpm.models.prospectivity import run_modeling


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de cartographie du potentiel uranifère à Madagascar")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Chemin du fichier YAML de configuration")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("=== Étape 1 : chargement et harmonisation des données ===")
    interim_ds = ingest_all(cfg)
    print(f"Jeu de données harmonisé, couches : {list(interim_ds.data_vars.keys())}")

    print("=== Étape 2 : calcul des indicateurs et du masque terrestre ===")
    features_ds = build_all_features(interim_ds, cfg)
    print(f"Indicateurs créés : {list(features_ds.data_vars.keys())}")

    audit_path = cfg.get("paths", {}).get("reports", {}).get("feature_audit")
    if audit_path:
        print(f"Enregistrement du contrôle spatial des indicateurs dans {audit_path}")
        generate_feature_stack_audit(features_ds, audit_path)

    print("=== Étape 3 : modélisation du potentiel (connaissances et anomalies) ===")
    model_maps = run_modeling(features_ds, cfg)

    print("=== Étape 4 : diagnostics et cartes de synthèse ===")
    generate_diagnostics_plot(features_ds, cfg["paths"]["reports"]["feature_diagnostics"])
    generate_summary_maps(cfg)

    stats = compute_prediction_area_stats(model_maps["consensus"])
    print(f"Part de la surface au-dessus des seuils de consensus : {stats}")
    print("Pipeline terminé avec succès.")


if __name__ == "__main__":
    main()
