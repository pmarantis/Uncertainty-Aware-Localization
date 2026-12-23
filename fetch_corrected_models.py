"""
Set up the model checkpoints for the corrected localization experiments.

Writes to ``checkpoints/corrected_labels``:

    best_model.ckpt         ADN backbone (random attenuation), downloaded from the ADN paper's public repository
    best_cqr_head.ckpt      CQR head for that backbone
    best_ascp_scale.ckpt    Adaptive SCP scale model for that backbone

The two UQ heads were trained on the head-training split of the prepared dataset. This repository stores only
their own weights (``uq_head_weights.pt``), because the ADN repository does not state a licence. The script joins
them with the downloaded backbone.

    python fetch_corrected_models.py
"""

import hashlib
import shutil
import urllib.request
from pathlib import Path

import torch

FOLDER = Path(__file__).resolve().parent / "checkpoints" / "corrected_labels"
ADN_URL = (
    "https://gitlab.kuleuven.be/networked-systems/public/"
    "data-augmentation-and-attention-for-csi-based-indoor-localization-in-changing-environments/-/raw/"
    "fbc6b2d/mlartifacts/524407912057534646/a1cfaf70f20f495b9633d6d6a16c742c/artifacts/best-model/best-model.ckpt"
)
ADN_SHA256 = "4fd6c9526dac70acccca30b0a6ee44e6122ead00b37794c5be329c9a802b51ba"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch_adn(target):
    if target.exists() and sha256(target) == ADN_SHA256:
        return
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(ADN_URL, timeout=60) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    if sha256(partial) != ADN_SHA256:
        partial.unlink()
        raise RuntimeError("The downloaded ADN checkpoint is not the expected file. Nothing was written.")
    partial.replace(target)


def main():
    adn_path = FOLDER / "best_model.ckpt"
    fetch_adn(adn_path)
    backbone = torch.load(adn_path, map_location="cpu", weights_only=True)["state_dict"]
    heads = torch.load(FOLDER / "uq_head_weights.pt", map_location="cpu", weights_only=True)
    for name, head in heads.items():
        state = {f"backbone.{k}": v for k, v in backbone.items()}
        state.update(head["state_dict"])
        torch.save({**head, "state_dict": state}, FOLDER / name)
    print(f"Checkpoints ready in {FOLDER}")


if __name__ == "__main__":
    main()
