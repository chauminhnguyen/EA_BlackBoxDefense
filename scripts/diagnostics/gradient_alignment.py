"""White-box analysis only; results are diagnostic, not black-box measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_medical_classifier.train import (  # noqa: E402
    ImageList,
    discover_dataset,
    make_model,
    split_class_files,
)
from src.classifier import (  # noqa: E402
    BlackBoxClassifier,
    NormalizedClassifier,
    surrogate_gradient,
)
from src.ges import GES  # noqa: E402


def _state(path: Path) -> tuple[dict, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint should be a mapping: {path}")
    state = payload.get("state_dict", payload.get("model_state_dict"))
    if state is None and all(torch.is_tensor(value) for value in payload.values()):
        state = payload
    if not isinstance(state, dict):
        raise TypeError(f"No state dict found in {path}")
    return {key.removeprefix("module."): value for key, value in state.items()}, payload


def _load(path: Path, architecture: str, num_classes: int) -> tuple[NormalizedClassifier, dict]:
    model = make_model(num_classes, pretrained=False, architecture=architecture)
    state, metadata = _state(path)
    model.load_state_dict(state, strict=True)
    return NormalizedClassifier(model).eval(), metadata


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(F.cosine_similarity(left.reshape(-1), right.reshape(-1), dim=0).item())


def _true_f_gradient(
    black_box_model: NormalizedClassifier,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    # DECISION: this direct f gradient is confined to this explicitly white-box diagnostic.
    inputs = images.detach().clone().requires_grad_(True)
    logits = black_box_model(inputs)
    loss = F.cross_entropy(logits, labels, reduction="sum")
    (gradient,) = torch.autograd.grad(loss, inputs)
    return gradient.detach()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kidney", "chest"), required=True)
    parser.add_argument("--black-box-checkpoint", type=Path, required=True)
    parser.add_argument("--surrogate-checkpoint", type=Path, required=True)
    parser.add_argument("--surrogate-architecture", choices=("resnet18", "densenet121"), required=True)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--N", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    name = "Kidney Cancer" if args.dataset == "kidney" else "Chest Cancer"
    _, classes = discover_dataset(name, args.input_dir)
    class_names, _, validation_items, _, _ = split_class_files(classes, args.seed, args.val_fraction)
    transform = transforms.Compose((transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()))
    imageset = ImageList(validation_items[: args.N], transform)
    loader = DataLoader(imageset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    black_box_model, _ = _load(args.black_box_checkpoint, "resnet18", len(class_names))
    surrogate, surrogate_metadata = _load(
        args.surrogate_checkpoint,
        args.surrogate_architecture,
        len(class_names),
    )
    black_box_model.to(args.device)
    surrogate.to(args.device)
    black_box = BlackBoxClassifier(black_box_model)

    rho_values = []
    ges_values = {
        f"alpha={alpha},P={P}": []
        for alpha in (0.5, 0.9, 0.99)
        for P in (16, 64)
    }
    image_index = 0
    for images, labels in loader:
        images, labels = images.to(args.device), labels.to(args.device)
        for offset in range(images.shape[0]):
            x = images[offset : offset + 1]
            y = labels[offset : offset + 1]
            f_gradient = _true_f_gradient(black_box_model, x, y)
            s_gradient = surrogate_gradient(surrogate, x, y)
            rho_values.append(_cosine(s_gradient, f_gradient))
            guide_model_cosine = rho_values[-1]

            for alpha in (0.5, 0.9, 0.99):
                for P in (16, 64):
                    ges = GES(P=P, sigma=0.05, alpha=alpha, k=1, beta=1.0, seed=202600 + image_index)
                    ges.update_subspace(s_gradient)
                    estimate, _ = ges.estimate(
                        x,
                        y,
                        black_box,
                        lambda probabilities, target: -probabilities.gather(
                            1, target.reshape(-1, 1)
                        ).clamp_min(1e-12).log().reshape(-1),
                    )
                    ges_values[f"alpha={alpha},P={P}"].append(_cosine(estimate, f_gradient))
            image_index += 1

    report = {
        "label": "diagnostic, not black-box",
        "dataset": name,
        "N": len(rho_values),
        "surrogate_architecture": args.surrogate_architecture,
        "surrogate_model_seed": surrogate_metadata.get("model_seed"),
        "rho_real_mean": sum(rho_values) / max(len(rho_values), 1),
        "rho_real_per_image": rho_values,
        "ges_cosine_means": {
            key: sum(values) / max(len(values), 1)
            for key, values in ges_values.items()
        },
        "black_box_query_count": black_box.query_count,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
