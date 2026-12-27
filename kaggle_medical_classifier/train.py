"""Train a small image classifier on the Chest Cancer and/or Kidney Cancer data.

Designed for a Kaggle notebook with the source dataset attached under
``/kaggle/input``. Each organ dataset is trained independently.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DATASET_NAMES = ("Chest Cancer", "Kidney Cancer")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def discover_dataset(dataset_name: str, input_root: Path) -> tuple[Path, dict[str, list[Path]]]:
    """Find a class-folder root, including the repository's repeated folder layout."""
    candidates: list[tuple[int, Path, dict[str, list[Path]]]] = []
    for parent in input_root.rglob("*"):
        if not parent.is_dir() or not any(part.casefold() == dataset_name.casefold() for part in parent.parts):
            continue
        classes = {
            child.name: image_files(child)
            for child in parent.iterdir()
            if child.is_dir() and image_files(child)
        }
        if len(classes) >= 2:
            candidates.append((sum(map(len, classes.values())), parent, classes))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find '{dataset_name}' class folders below {input_root}. "
            "Attach the dataset to the notebook's Input panel."
        )
    _, root, classes = max(candidates, key=lambda item: item[0])
    return root, dict(sorted(classes.items()))


def split_class_files(classes: dict[str, list[Path]], seed: int, val_fraction: float):
    rng = random.Random(seed)
    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []
    names = list(classes)
    # Collapse same-class copies and exclude byte-identical files with conflicting labels.
    digest_paths: dict[str, list[tuple[int, Path]]] = {}
    for label, name in enumerate(names):
        for path in classes[name]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            digest_paths.setdefault(digest, []).append((label, path))

    unique_paths = {name: [] for name in names}
    ambiguous_count = 0
    same_class_duplicates = 0
    for copies in digest_paths.values():
        labels = {label for label, _ in copies}
        if len(labels) > 1:
            ambiguous_count += len(copies)
            continue
        label = copies[0][0]
        unique_paths[names[label]].append(copies[0][1])
        same_class_duplicates += len(copies) - 1

    for label, name in enumerate(names):
        paths = unique_paths[name]
        rng.shuffle(paths)
        if len(paths) < 2:
            raise ValueError(
                f"Class '{name}' has fewer than two unique, unambiguous images after duplicate filtering; "
                f"found {len(paths)}"
            )
        val_count = max(1, round(len(paths) * val_fraction))
        val_count = min(val_count, len(paths) - 1)
        val_items.extend((p, label) for p in paths[:val_count])
        train_items.extend((p, label) for p in paths[val_count:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return names, train_items, val_items, same_class_duplicates, ambiguous_count


class ImageList(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


def make_model(num_classes: int, pretrained: bool, architecture: str = "resnet18") -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    architecture = architecture.lower()
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            model = models.resnet18(weights=weights)
        except Exception as exc:
            if not pretrained:
                raise
            print(f"Pretrained weights unavailable ({exc}); initializing ResNet18 from scratch.")
            model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        try:
            model = models.densenet121(weights=weights)
        except Exception as exc:
            if not pretrained:
                raise
            print(f"Pretrained weights unavailable ({exc}); initializing DenseNet121 from scratch.")
            model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        raise ValueError("architecture must be 'resnet18' or 'densenet121'")
    return model


def split_hash(items: list[tuple[Path, int]]) -> str:
    digest = hashlib.sha256()
    for path, label in sorted(items, key=lambda item: (str(item[0]).casefold(), item[1])):
        digest.update(str(Path(path).resolve()).casefold().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(label).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def prune_epoch_checkpoints(checkpoint_dir: Path, keep: int) -> None:
    """Keep only the newest `keep` periodic epoch checkpoints."""
    if keep < 1:
        return
    checkpoints = sorted(checkpoint_dir.glob("epoch_*.pth"), key=lambda path: path.name)
    for stale in checkpoints[:-keep]:
        stale.unlink(missing_ok=True)


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()
        for actual, predicted in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
            matrix[actual, predicted] += 1
    return total_loss / max(total, 1), correct / max(total, 1), matrix


def train_one(dataset_name: str, args, device: torch.device) -> None:
    root, classes = discover_dataset(dataset_name, Path(args.input_dir))
    names, train_items, val_items, duplicate_count, ambiguous_count = split_class_files(
        classes, args.split_seed, args.val_fraction
    )
    train_paths = {str(path.resolve()).casefold() for path, _ in train_items}
    validation_paths = {str(path.resolve()).casefold() for path, _ in val_items}
    if train_paths & validation_paths:
        raise AssertionError("Training split contains validation images")
    training_split_hash = split_hash(train_items)
    validation_split_hash = split_hash(val_items)
    print(f"\n{dataset_name}: {root}")
    print("Images by class:", {name: len(classes[name]) for name in names})
    print(f"Filtered {duplicate_count} same-class exact copies and {ambiguous_count} exact copies with conflicting labels.")
    print(
        "Train per-class counts:",
        {names[label]: count for label, count in Counter(label for _, label in train_items).items()},
    )
    print(
        "Validation per-class counts:",
        {names[label]: count for label, count in Counter(label for _, label in val_items).items()},
    )
    print(f"Split seed={args.split_seed}; model seed={args.model_seed}; architecture={args.architecture}")
    print(f"Train: {len(train_items)} | validation: {len(val_items)} | classes: {names}")

    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    train_loader = DataLoader(ImageList(train_items, train_transform), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(ImageList(val_items, eval_transform), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    if args.model_seed_is_explicit:
        seed_everything(args.model_seed)
    model = make_model(len(names), args.pretrained, architecture=args.architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    output_dir = Path(args.output_dir) / dataset_name.lower().replace(" ", "_")
    if args.no_overwrite and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing training output directory: {output_dir}"
        )
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
        val_loss, val_accuracy, _ = evaluate(model, val_loader, device, len(names))
        row = {"epoch": epoch, "train_loss": running_loss / max(seen, 1),
               "val_loss": val_loss, "val_accuracy": val_accuracy}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs}: train_loss={row['train_loss']:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())

        # Save full recovery checkpoints only at the configured epoch gap.
        # The final epoch is always saved, even if it is not on the gap.
        should_save = epoch % args.checkpoint_every == 0 or epoch == args.epochs
        if should_save:
            epoch_checkpoint = {
                "epoch": epoch,
                "model_name": args.architecture,
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "class_names": names,
                "image_size": args.image_size,
                "mean": (0.485, 0.456, 0.406),
                "std": (0.229, 0.224, 0.225),
                "train_loss": row["train_loss"],
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "best_validation_accuracy_so_far": best_accuracy,
            }
            checkpoint_path = checkpoint_dir / f"epoch_{epoch:03d}.pth"
            torch.save(epoch_checkpoint, checkpoint_path)
            prune_epoch_checkpoints(checkpoint_dir, args.keep_checkpoints)
            print(f"Saved epoch checkpoint: {checkpoint_path}")

    model.load_state_dict(best_state)
    val_loss, val_accuracy, matrix = evaluate(model, val_loader, device, len(names))
    checkpoint = {
        "model_name": args.architecture, "state_dict": model.cpu().state_dict(),
        "class_names": names, "image_size": args.image_size,
        "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225),
        "architecture": args.architecture,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "training_split_sha256": training_split_hash,
        "validation_split_sha256": validation_split_hash,
    }
    torch.save(checkpoint, output_dir / "best_model.pth")
    report = {
        "dataset": dataset_name, "source": str(root), "class_counts": {n: len(classes[n]) for n in names},
        "architecture": args.architecture,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "training_split_sha256": training_split_hash,
        "validation_split_sha256": validation_split_hash,
        "same_class_exact_duplicates_removed": duplicate_count,
        "cross_class_ambiguous_images_removed": ambiguous_count,
        "train_count": len(train_items), "validation_count": len(val_items),
        "best_validation_accuracy": val_accuracy, "best_validation_loss": val_loss,
        "class_names": names, "confusion_matrix_rows_actual_cols_predicted": matrix.tolist(),
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved checkpoint and metrics to {output_dir}")
    print("Validation confusion matrix (rows=actual, columns=predicted):")
    print(matrix)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("chest", "kidney", "both"), default="both")
    parser.add_argument("--input-dir", default="/kaggle/input")
    parser.add_argument("--output-dir", default="/kaggle/working/medical_models")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Split RNG seed; defaults to --seed for backward compatibility.")
    parser.add_argument("--model-seed", type=int, default=None,
                        help="Model/training RNG seed; defaults to --seed for backward compatibility.")
    parser.add_argument("--architecture", choices=("resnet18", "densenet121"), default="resnet18")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet weights (requires them in Kaggle cache or Internet).")
    parser.add_argument("--checkpoint-every", type=int, default=5,
                        help="Save a full epoch checkpoint every N epochs.")
    parser.add_argument("--keep-checkpoints", type=int, default=3,
                        help="Maximum number of periodic epoch_*.pth checkpoints to retain.")
    parser.add_argument("--no-overwrite", action="store_true",
                        help="Fail if the selected dataset output directory already contains files.")
    return parser.parse_args()


def main():
    args = parse_args()
    args.model_seed_is_explicit = args.model_seed is not None
    args.split_seed = args.seed if args.split_seed is None else args.split_seed
    args.model_seed = args.seed if args.model_seed is None else args.model_seed
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.checkpoint_every < 1
        or args.keep_checkpoints < 1
        or not 0 < args.val_fraction < 1
    ):
        raise ValueError(
            "epochs, batch-size, checkpoint-every, and keep-checkpoints must be positive; "
            "val-fraction must be between 0 and 1"
        )
    seed_everything(args.model_seed if args.model_seed_is_explicit else args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    selected = DATASET_NAMES if args.dataset == "both" else ("Chest Cancer" if args.dataset == "chest" else "Kidney Cancer",)
    for dataset_name in selected:
        train_one(dataset_name, args, device)


if __name__ == "__main__":
    main()
