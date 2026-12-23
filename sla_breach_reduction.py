"""
SLA-breach reduction of the UQ methods compared with the ADN model alone.

The ADN alone gives a position without a per-sample radius. The baseline therefore draws the same fixed circle around
every ADN position, with the mean radius of the UQ method. A breach is a sample whose true position lies outside its
circle. The script reads the prediction files written by the experiment scripts.

    python sla_breach_reduction.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "output/corrected_labels/uq_engine_experiments/pooled_scenarios"


def breach_table(predictions):
    rows = []
    for target, g in predictions.groupby("target_assurance"):
        error, radius = g["euclidean_error_mm"].to_numpy(), g["final_radius_mm"].to_numpy()
        uq, adn = np.mean(error > radius), np.mean(error > radius.mean())
        rows.append({
            "target_pct": 100 * target,
            "uq_breach_pct": 100 * uq,
            "adn_breach_pct": 100 * adn,
            "breach_reduction_pct": 100 * (1 - uq / adn),
            "mean_radius_mm": radius.mean(),
            "fixed_radius_for_same_breach_mm": np.quantile(error, 1 - uq),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SLA-breach reduction compared with the ADN alone.")
    parser.add_argument("files", nargs="*", type=Path, default=[
        RESULTS / "CQR/cqr_predictions.csv", RESULTS / "ASCP/adaptive_scp_predictions.csv"])
    for path in parser.parse_args().files:
        print(path.name)
        print(breach_table(pd.read_csv(path)).round(1).to_string(index=False), "\n")
