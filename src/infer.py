import argparse
from pathlib import Path
from typing import Optional

import torch

from src.classifier import BlackBoxClassifier
from src.conformal import ConformalPredictor, predict_set
from src.denoiser import Denoiser


def infer_one(
    x: torch.Tensor,
    zip_purifier,
    denoiser: torch.nn.Module,
    black_box: BlackBoxClassifier,
    conformal: ConformalPredictor,
) -> tuple[torch.Tensor, list[int]]:
    denoiser.eval()
    with torch.no_grad():
        purified = denoiser(zip_purifier.purify(x))
        probabilities = black_box.query(purified)
        prediction_set = predict_set(probabilities, conformal)[0]
    return purified, prediction_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--denoiser", required=True)
    parser.add_argument("--conformal", required=True)
    parser.add_argument("--diffusion", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--image")
    args = parser.parse_args()

    raise RuntimeError(
        "Real classifier, denoiser architecture, and dataset image loading "
        "must be supplied by the caller; no checkpoint paths were invented."
    )


if __name__ == "__main__":
    main()
