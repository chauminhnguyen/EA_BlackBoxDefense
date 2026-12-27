"""Inspect classifier checkpoints and measure held-out validation/attack metrics.

Inputs and all adversarial perturbations are in [0, 1] pixel space. ImageNet
normalization is applied inside NormalizedClassifier before ResNet18 inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_medical_classifier.train import (  # noqa: E402
    ImageList,
    discover_dataset,
    make_model,
    split_hash,
    split_class_files,
)
from src.attacks import adversarial_attack, perturbation_metrics  # noqa: E402
from src.classifier import (  # noqa: E402
    BlackBoxClassifier,
    NormalizedClassifier,
    assert_distinct_classifiers,
)
from src.data import item_class_counts, partition_validation_items  # noqa: E402


def checkpoint_state(path: Path) -> tuple[dict, dict | None]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload if isinstance(payload, dict) else None
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        state = payload["state_dict"]
    elif isinstance(payload, dict) and isinstance(payload.get("model_state_dict"), dict):
        state = payload["model_state_dict"]
    elif isinstance(payload, dict) and all(torch.is_tensor(value) for value in payload.values()):
        state = payload
    else:
        raise TypeError(f"Unsupported checkpoint contents in {path}")
    normalized = {key.removeprefix("module."): value for key, value in state.items()}
    return normalized, metadata


def load_classifier(
    path: Path,
    num_classes: int,
    architecture: str | None = None,
) -> tuple[NormalizedClassifier, dict | None]:
    state, metadata = checkpoint_state(path)
    architecture = architecture or (
        metadata.get("architecture", metadata.get("model_name", "resnet18"))
        if isinstance(metadata, dict)
        else "resnet18"
    )
    model = make_model(num_classes=num_classes, pretrained=False, architecture=architecture)
    model.load_state_dict(state, strict=True)
    return NormalizedClassifier(model).eval(), metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kidney", "chest"), required=True)
    parser.add_argument("--black-box-checkpoint", type=Path, required=True)
    parser.add_argument("--surrogate-checkpoint", type=Path)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--defense-seed", type=int, default=420)
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--attack-max-samples",
        type=int,
        help="Optional deterministic validation prefix for attack metrics; default evaluates all validation items.",
    )
    args = parser.parse_args()
    if args.attack_max_samples is not None and args.attack_max_samples < 1:
        parser.error("--attack-max-samples must be positive")

    dataset_name = "Kidney Cancer" if args.dataset == "kidney" else "Chest Cancer"
    _, class_files = discover_dataset(dataset_name, args.input_dir)
    class_names, train_items, val_items, duplicates, ambiguous = split_class_files(
        class_files, args.seed, args.val_fraction
    )
    train_paths = {str(path.resolve()).casefold() for path, _ in train_items}
    validation_paths = {str(path.resolve()).casefold() for path, _ in val_items}
    if train_paths & validation_paths:
        raise AssertionError("Black-box training and validation images overlap")
    calibration_items, test_items = partition_validation_items(
        val_items,
        calibration_fraction=args.calibration_fraction,
        seed=args.defense_seed,
    )
    calibration_paths = {str(Path(path).resolve()).casefold() for path, _ in calibration_items}
    test_paths = {str(Path(path).resolve()).casefold() for path, _ in test_items}
    if calibration_paths & test_paths:
        raise AssertionError("Defense calibration and test images overlap")
    if (calibration_paths | test_paths) != validation_paths:
        raise AssertionError("Defense calibration/test items must partition black-box validation")
    if train_paths & (calibration_paths | test_paths):
        raise AssertionError("Defense calibration/test images overlap black-box training")
    transform = transforms.Compose((
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ))
    evaluation_items = val_items if args.attack_max_samples is None else val_items[:args.attack_max_samples]
    validation_loader = DataLoader(
        ImageList(evaluation_items, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    if not args.black_box_checkpoint.is_file():
        raise FileNotFoundError(args.black_box_checkpoint)
    black_box_model, black_box_metadata = load_classifier(args.black_box_checkpoint, len(class_names))
    black_box = BlackBoxClassifier(black_box_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    black_box.model.to(device)

    clean_correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in validation_loader:
            images = images.to(device)
            labels = labels.to(device)
            probabilities = black_box.query(images, purpose="eval")
            clean_correct += int((probabilities.argmax(1) == labels).sum().item())
            total += labels.numel()

    report = {
        "dataset": dataset_name,
        "black_box_checkpoint": str(args.black_box_checkpoint.resolve()),
        "architecture": (
            black_box_metadata.get("architecture", black_box_metadata.get("model_name", "resnet18"))
            if isinstance(black_box_metadata, dict)
            else "resnet18"
        ),
        "classes": class_names,
        "image_size": args.image_size,
        "validation_split": {
            "seed": args.seed,
            "val_fraction": args.val_fraction,
            "train_count": len(train_items),
            "validation_count": total,
            "accuracy_evaluated_count": len(evaluation_items),
            "exact_duplicates_removed": duplicates,
            "cross_class_ambiguous_removed": ambiguous,
        },
        "black_box_validation_accuracy": clean_correct / max(total, 1),
        "black_box_queries": black_box.eval_queries,
        "per_class_counts": {
            "black_box_train": item_class_counts(train_items, class_names),
            "black_box_validation": item_class_counts(val_items, class_names),
            "defense_calibration": item_class_counts(calibration_items, class_names),
            "defense_test": item_class_counts(test_items, class_names),
        },
        "split_hashes": {
            "black_box_train": split_hash(train_items),
            "black_box_validation": split_hash(val_items),
            "defense_calibration": split_hash(calibration_items),
            "defense_test": split_hash(test_items),
        },
    }

    if args.surrogate_checkpoint is None:
        report["surrogate"] = "No distinct surrogate checkpoint supplied or found."
        report["attack_asr"] = "not run: attacks require the separate surrogate gradient source."
        report["proposal"] = (
            "Train a distinct surrogate on this dataset's training split using the existing "
            "ResNet18 factory with a different seed, or add a different architecture. "
            "Use its own checkpoint path, then rerun this script. No training was started."
        )
        print(json.dumps(report, indent=2))
        return 0

    if not args.surrogate_checkpoint.is_file():
        raise FileNotFoundError(args.surrogate_checkpoint)
    surrogate, surrogate_metadata = load_classifier(args.surrogate_checkpoint, len(class_names))
    surrogate = surrogate.to(device)
    assert_distinct_classifiers(
        black_box.model,
        surrogate,
        str(args.black_box_checkpoint),
        str(args.surrogate_checkpoint),
    )
    expected_train_hash = split_hash(train_items)
    if surrogate_metadata is None or surrogate_metadata.get("training_split_sha256") != expected_train_hash:
        raise AssertionError("Surrogate checkpoint training split hash does not match black-box train split")
    if train_paths & validation_paths:
        raise AssertionError("Surrogate train set includes a black-box validation image")

    surrogate_correct = 0
    surrogate_total = 0
    clean_correct_for_asr = 0
    attack_samples_seen = 0
    attack_counts = {name: [0, 0] for name in ("fgsm", "pgd", "deepfool")}
    perturbation_stats = {name: {"mean_l2": 0.0, "mean_linf": 0.0, "count": 0} for name in attack_counts}
    with torch.no_grad():
        for images, labels in validation_loader:
            images, labels = images.to(device), labels.to(device)
            surrogate_probabilities = surrogate(images)
            surrogate_correct += int((surrogate_probabilities.argmax(1) == labels).sum().item())
            surrogate_total += labels.numel()

    attack_items = evaluation_items
    attack_loader = DataLoader(
        ImageList(attack_items, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    for images, labels in attack_loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            black_box_clean = black_box.query(images, purpose="eval")
        if args.attack_max_samples is not None:
            remaining = args.attack_max_samples - attack_samples_seen
            if remaining <= 0:
                continue
            images = images[:remaining]
            labels = labels[:remaining]
            black_box_clean = black_box_clean[:remaining]
        attack_samples_seen += labels.numel()
        clean_correct = black_box_clean.argmax(1) == labels
        clean_correct_for_asr += int(clean_correct.sum().item())
        attack_images = images[clean_correct]
        attack_labels = labels[clean_correct]
        if attack_labels.numel() == 0:
            continue
        for attack_name in attack_counts:
            attacked = adversarial_attack(attack_images, attack_labels, surrogate, attack_name)
            stats = perturbation_metrics(attack_images, attacked)
            perturbation_stats[attack_name]["mean_l2"] += stats["mean_l2"] * attack_labels.numel()
            perturbation_stats[attack_name]["mean_linf"] += stats["mean_linf"] * attack_labels.numel()
            perturbation_stats[attack_name]["count"] += attack_labels.numel()
            with torch.no_grad():
                attacked_predictions = black_box.query(attacked, purpose="eval").argmax(1)
            valid = clean_correct
            attack_counts[attack_name][0] += int((attacked_predictions != attack_labels).sum().item())
            attack_counts[attack_name][1] += int(valid.sum().item())

    report["surrogate_checkpoint"] = str(args.surrogate_checkpoint.resolve())
    report["surrogate_metadata"] = {
        key: surrogate_metadata.get(key)
        for key in (
            "architecture",
            "split_seed",
            "model_seed",
            "training_split_sha256",
            "validation_split_sha256",
        )
    }
    report["surrogate_validation_accuracy"] = surrogate_correct / max(surrogate_total, 1)
    report["attack_evaluation"] = {
        "validation_samples_considered": attack_samples_seen,
        "validation_samples_total": total,
        "black_box_clean_correct_denominator": clean_correct_for_asr,
        "norm_population": "black-box clean-correct samples in attack evaluation subset",
        "subset_cap": args.attack_max_samples,
    }
    report["untargeted_attack_asr_on_black_box"] = {
        name: numerator / max(denominator, 1)
        for name, (numerator, denominator) in attack_counts.items()
    }
    report["mean_perturbation_norms_pixel_space"] = {
        name: {
            metric: total / max(stats["count"], 1)
            for metric, total in stats.items()
            if metric != "count"
        }
        for name, stats in perturbation_stats.items()
    }
    report["attack_pixel_space"] = {
        "input_range": "[0, 1]",
        "normalization": "inside NormalizedClassifier, ImageNet mean/std",
        "fgsm_pgd_epsilon": "8/255 pixel units",
        "deepfool": "unbounded L2 perturbation",
    }
    report["black_box_queries"] = black_box.eval_queries
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
