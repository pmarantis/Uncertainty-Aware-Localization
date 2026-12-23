"""
Prepare the KUL nomadic ULA dataset the way the ADN paper's authors did.

The public ``nomadic_dataset`` download needs two steps that the ADN repository no longer documents:

1. ``user_positions.npy`` must hold the four fixed user positions, not the 252,004 grid points of the
   dense dataset. Each user stood at the centre of one of the four positioners (251 x 251 points each).
   Source: ``generate_labels_nomadic.py`` in the history of the KU Leuven repository (commit 49e338b)
   and the dataset author's reply on the IEEE DataPort page.
2. The antenna order must be rotated by 16 channels, or the ADN checkpoints published by KU Leuven
   give errors above 1 m. Training a new ADN does not need this step.
   Source: ``update_nomadic_ULA.py`` in the same history (commit b16d499).

The source folder is never changed.

    python prepare_kul_nomadic.py

reads ``data/nomadic_dataset/ULA_lab_LoS`` and writes ``data/nomadic_dataset_prepared/ULA_lab_LoS``.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

GRID = 251  # points per side of one positioner
USER_ROWS = [p * GRID * GRID + GRID * (GRID // 2) + GRID // 2 for p in range(4)]
ANTENNA_SHIFT = 16


def prepare(source, target, rotate_antennas=True):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError("Use a new target folder. The source data is left unchanged.")
    if (target / "samples").exists():
        raise FileExistsError(f"{target / 'samples'} already exists. Choose an empty target folder.")

    positions = np.load(source / "user_positions.npy")
    if len(positions) == 4 * GRID * GRID:
        positions = positions[USER_ROWS]
    elif len(positions) != 4:
        raise ValueError(f"Expected 4 or {4 * GRID * GRID} rows in user_positions.npy, found {len(positions)}.")

    files = sorted((source / "samples").glob("channel_measurement_*.npy"))
    if not files:
        raise FileNotFoundError(f"No samples found in {source / 'samples'}.")

    (target / "samples").mkdir(parents=True)
    np.save(target / "user_positions.npy", positions)
    if (source / "antenna_positions.npy").exists():
        shutil.copy2(source / "antenna_positions.npy", target / "antenna_positions.npy")
    for f in files:
        sample = np.load(f)
        if rotate_antennas:
            sample = np.roll(sample, -ANTENNA_SHIFT, axis=0)
        np.save(target / "samples" / f.name, sample)
    return positions, len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the KUL nomadic ULA dataset for the ADN model.")
    base = Path(__file__).resolve().parent / "data"
    parser.add_argument("source", nargs="?", type=Path, default=base / "nomadic_dataset/ULA_lab_LoS")
    parser.add_argument("target", nargs="?", type=Path, default=base / "nomadic_dataset_prepared/ULA_lab_LoS")
    parser.add_argument("--keep-antenna-order", action="store_true", help="do not rotate the antennas")
    args = parser.parse_args()
    positions, count = prepare(args.source, args.target, not args.keep_antenna_order)
    print(f"Wrote {count} samples. User positions (mm):\n{positions[:, :2]}")
