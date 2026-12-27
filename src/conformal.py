import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch


@dataclass
class ConformalPredictor:
    q_hat: float
    alpha: float

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q_hat": self.q_hat, "alpha": self.alpha}, target)

    @classmethod
    def load(cls, path: str) -> "ConformalPredictor":
        payload = torch.load(path, map_location="cpu")
        return cls(q_hat=float(payload["q_hat"]), alpha=float(payload["alpha"]))


def calibrate(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.1,
) -> ConformalPredictor:
    n = int(labels.numel())
    if n == 0:
        raise ValueError("Calibration set is empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not n > (1.0 - alpha) / alpha:
        raise AssertionError(
            f"Conformal calibration requires n > (1-alpha)/alpha; got n={n}"
        )
    if probabilities.shape[0] != n:
        raise ValueError("Probabilities and labels have different batch sizes")

    scores = 1.0 - probabilities.gather(
        1,
        labels.view(-1, 1).to(probabilities.device),
    ).reshape(-1)
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(level, 1.0)
    q_hat = float(torch.quantile(scores.detach().float().cpu(), level, interpolation="higher"))
    return ConformalPredictor(q_hat=q_hat, alpha=alpha)


def predict_set(
    probabilities: torch.Tensor,
    predictor: ConformalPredictor,
) -> list[list[int]]:
    scores = 1.0 - probabilities
    # DECISION D6: standard conformal inclusion is <= q_hat.
    mask = scores <= predictor.q_hat
    return [
        [int(index) for index in torch.nonzero(row, as_tuple=False).flatten().tolist()]
        for row in mask
    ]


def conformal_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    predictor: ConformalPredictor,
) -> dict:
    sets = predict_set(probabilities, predictor)
    covered = sum(labels[index].item() in set_items for index, set_items in enumerate(sets))
    return {
        "coverage": covered / max(len(labels), 1),
        "average_set_size": sum(len(set_items) for set_items in sets) / max(len(sets), 1),
    }
