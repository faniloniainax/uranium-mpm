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
    parser = argparse.ArgumentParser(description="Madagascar Uranium Prospectivity Mapping Pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("=== Step 1: Ingesting & Harmonizing Inputs ===")
    interim_ds = ingest_all(cfg)
    print(f"Harmonized dataset ready with variables: {list(interim_ds.data_vars.keys())}")

    print("=== Step 2: Building Indicator Features & Land Mask ===")
    features_ds = build_all_features(interim_ds, cfg)
    print(f"Features created: {list(features_ds.data_vars.keys())}")

    audit_path = cfg.get("paths", {}).get("reports", {}).get("feature_audit")
    if audit_path:
        print(f"Exporting feature stack spatial audit to {audit_path}")
        generate_feature_stack_audit(features_ds, audit_path)

    print("=== Step 3: Prospectivity Modeling (Knowledge + Anomaly) ===")
    model_maps = run_modeling(features_ds, cfg)

    print("=== Step 4: Diagnostic Validation & Report Maps ===")
    generate_diagnostics_plot(features_ds, cfg["paths"]["reports"]["feature_diagnostics"])
    generate_summary_maps(cfg)

    stats = compute_prediction_area_stats(model_maps["consensus"])
    print(f"Consensus Prospectivity Area Stats: {stats}")
    print("Pipeline run completed successfully.")


if __name__ == "__main__":
    main()
