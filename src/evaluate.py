import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Iterable

import torch

from src.attacks import add_patch_attack
from src.classifier import BlackBoxClassifier
from src.conformal import ConformalPredictor, conformal_metrics, predict_set


def binomial_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial coverage/accuracy estimate."""
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("require total >= 1 and 0 <= successes <= total")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    observed = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (observed + z2 / (2.0 * total)) / denominator
    half_width = z * math.sqrt(
        observed * (1.0 - observed) / total + z2 / (4.0 * total * total)
    ) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def psnr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    mse = torch.mean((reference.detach() - estimate.detach()) ** 2).item()
    if mse <= 0:
        return float("inf")
    return float(10.0 * __import__("math").log10(1.0 / mse))


def simple_ssim(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = reference.mean(dim=(-2, -1), keepdim=True)
    mu_y = estimate.mean(dim=(-2, -1), keepdim=True)
    sigma_x = ((reference - mu_x) ** 2).mean(dim=(-2, -1), keepdim=True)
    sigma_y = ((estimate - mu_y) ** 2).mean(dim=(-2, -1), keepdim=True)
    sigma_xy = ((reference - mu_x) * (estimate - mu_y)).mean(dim=(-2, -1), keepdim=True)
    value = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    )
    return float(value.mean().item())


def evaluate_defense(
    loader: Iterable,
    zip_purifier,
    denoiser: torch.nn.Module,
    black_box: BlackBoxClassifier,
    conformal: ConformalPredictor,
) -> dict:
    clean_correct = 0
    clean_attacked_correct = 0
    defended_clean_correct = 0
    defended_attacked_correct = 0
    total = 0
    psnr_values = []
    ssim_values = []
    all_probabilities = []
    all_labels = []
    clean_probabilities = []
    attacked_probabilities = []
    clean_labels = []
    attacked_labels = []

    denoiser.eval()
    for x, y in loader:
        x = x.to(next(denoiser.parameters()).device)
        y = y.to(x.device)
        attacked = add_patch_attack(x, patch_size=4, value=1.0)

        with torch.no_grad():
            clean_probs = black_box.query(x)
            attacked_probs = black_box.query(attacked)
            purified_clean = denoiser(zip_purifier.purify(x))
            purified_attacked = denoiser(zip_purifier.purify(attacked))
            defended_clean_probs = black_box.query(purified_clean)
            defended_attacked_probs = black_box.query(purified_attacked)

        clean_correct += int((clean_probs.argmax(1) == y).sum().item())
        clean_attacked_correct += int((attacked_probs.argmax(1) == y).sum().item())
        defended_clean_correct += int((defended_clean_probs.argmax(1) == y).sum().item())
        defended_attacked_correct += int((defended_attacked_probs.argmax(1) == y).sum().item())
        total += x.shape[0]

        psnr_values.append(psnr(x, purified_clean))
        ssim_values.append(simple_ssim(x, purified_clean))
        all_probabilities.append(defended_clean_probs)
        all_probabilities.append(defended_attacked_probs)
        all_labels.append(y)
        all_labels.append(y)
        clean_probabilities.append(defended_clean_probs)
        attacked_probabilities.append(defended_attacked_probs)
        clean_labels.append(y)
        attacked_labels.append(y)

    probabilities = torch.cat(all_probabilities, dim=0)
    labels = torch.cat(all_labels, dim=0)
    conformal_result = conformal_metrics(probabilities, labels, conformal)
    clean_probs = torch.cat(clean_probabilities, dim=0)
    attacked_probs = torch.cat(attacked_probabilities, dim=0)
    clean_y = torch.cat(clean_labels, dim=0)
    attacked_y = torch.cat(attacked_labels, dim=0)
    clean_conformal = conformal_metrics(clean_probs, clean_y, conformal)
    attacked_conformal = conformal_metrics(attacked_probs, attacked_y, conformal)
    clean_covered = int(sum(
        clean_y[index].item() in set_items
        for index, set_items in enumerate(predict_set(clean_probs, conformal))
    ))
    attacked_covered = int(sum(
        attacked_y[index].item() in set_items
        for index, set_items in enumerate(predict_set(attacked_probs, conformal))
    ))
    return {
        "clean_accuracy_without_defense": clean_correct / max(total, 1),
        "attacked_accuracy_without_defense": clean_attacked_correct / max(total, 1),
        "clean_accuracy_with_defense": defended_clean_correct / max(total, 1),
        "attacked_accuracy_with_defense": defended_attacked_correct / max(total, 1),
        "conformal_coverage": conformal_result["coverage"],
        "average_set_size": conformal_result["average_set_size"],
        "clean_conformal_coverage": clean_conformal["coverage"],
        "clean_coverage_ci95": binomial_confidence_interval(clean_covered, len(clean_y)),
        "clean_average_set_size": clean_conformal["average_set_size"],
        "attacked_conformal_coverage": attacked_conformal["coverage"],
        "attacked_coverage_ci95": binomial_confidence_interval(attacked_covered, len(attacked_y)),
        "attacked_average_set_size": attacked_conformal["average_set_size"],
        "psnr_clean": sum(psnr_values) / max(len(psnr_values), 1),
        "ssim_clean": sum(ssim_values) / max(len(ssim_values), 1),
        "total_classifier_queries": black_box.query_count,
    }


def write_evaluation(
    results: dict,
    json_path: str,
    markdown_path: str,
) -> None:
    json_target = Path(json_path)
    markdown_target = Path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(results, indent=2), encoding="utf-8")

    rows = [
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in results.items():
        rows.append(f"| {key} | {value:.6g} |")
    markdown_target.write_text("\n".join(rows) + "\n", encoding="utf-8")
