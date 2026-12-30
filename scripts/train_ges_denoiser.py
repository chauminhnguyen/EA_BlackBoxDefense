"""Train a DnCNN purifier with surrogate-guided black-box GES."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_medical_classifier.train import ImageList, discover_dataset, split_class_files, split_hash
from scripts.check_checkpoints import load_classifier
from src.attacks import adversarial_attack
from src.classifier import BlackBoxClassifier, assert_distinct_classifiers, surrogate_gradient
from src.denoiser import Denoiser
from src.ges import GES


def resolve_path(path: Path, *, must_exist: bool) -> Path:
    """Resolve user paths from cwd first, then from the checked-out repository root."""
    path = path.expanduser()
    candidates = [path] if path.is_absolute() else [path, ROOT / path]
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.exists() or not must_exist:
            return candidate
    searched = ", ".join(str(candidate.resolve()) for candidate in candidates)
    raise FileNotFoundError(f"Path not found: {path}. Checked: {searched}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kidney", "chest"), default="kidney")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--black-box-checkpoint", type=Path, required=True)
    parser.add_argument("--surrogate-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-train-samples", type=int, default=0,
                        help="0 uses the full clean training split")
    parser.add_argument("--max-eval-samples", type=int, default=512,
                        help="0 uses the full held-out validation split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--P", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    if args.max_train_samples < 0 or args.max_eval_samples < 0 or args.batch_size < 1 or args.epochs < 1:
        parser.error("sample caps must be nonnegative; batch and epoch counts must be positive")
    args.black_box_checkpoint = resolve_path(args.black_box_checkpoint, must_exist=True)
    args.surrogate_checkpoint = resolve_path(args.surrogate_checkpoint, must_exist=True)
    args.input_dir = resolve_path(args.input_dir, must_exist=True)
    args.output = resolve_path(args.output, must_exist=False)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite denoiser output: {args.output}")

    torch.manual_seed(args.seed)
    dataset_name = "Kidney Cancer" if args.dataset == "kidney" else "Chest Cancer"
    _, class_files = discover_dataset(dataset_name, args.input_dir)
    class_names, train_items, val_items, _, _ = split_class_files(class_files, 42, 0.2)
    used_train_items = train_items if args.max_train_samples == 0 else train_items[:args.max_train_samples]
    transform = transforms.Compose((transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor()))
    loader = DataLoader(ImageList(used_train_items, transform), batch_size=args.batch_size,
                        shuffle=True, num_workers=0)
    eval_items = val_items if args.max_eval_samples == 0 else val_items[:args.max_eval_samples]
    eval_loader = DataLoader(ImageList(eval_items, transform), batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    black_box_model, _ = load_classifier(args.black_box_checkpoint, len(class_names), "resnet18")
    surrogate, surrogate_meta = load_classifier(args.surrogate_checkpoint, len(class_names))
    assert_distinct_classifiers(black_box_model, surrogate,
                                str(args.black_box_checkpoint), str(args.surrogate_checkpoint))
    if surrogate_meta is None or surrogate_meta.get("training_split_sha256") != split_hash(train_items):
        raise AssertionError("Surrogate was not trained on the black-box training split")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser = Denoiser().to(device)
    black_box = BlackBoxClassifier(black_box_model.to(device))
    surrogate = surrogate.to(device).eval()
    for parameter in surrogate.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=1e-4)
    ges = GES(P=args.P, sigma=args.sigma, alpha=args.alpha, k=1, beta=1.0, seed=args.seed)

    history = []
    for epoch in range(1, args.epochs + 1):
        denoiser.train()
        epoch_loss = 0.0
        seen = 0
        for clean, labels in loader:
            clean, labels = clean.to(device), labels.to(device)
            # Training is clean-only. Adversarial examples are reserved for evaluation below.
            purified = denoiser(clean)
            gradients = []
            losses = []
            for index in range(clean.shape[0]):
                x = purified[index:index + 1]
                y = labels[index:index + 1]
                guide = surrogate_gradient(surrogate, x, y)
                ges.update_subspace(guide)
                g_x, estimate_loss = ges.estimate(
                    x, y, black_box,
                    lambda probabilities, target: -probabilities.gather(
                        1, target[:, None]
                    ).clamp_min(1e-12).log().reshape(-1),
                )
                gradients.append(g_x)
                losses.append(estimate_loss)

            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(purified, torch.cat(gradients, dim=0) / clean.shape[0])
            optimizer.step()
            epoch_loss += float(sum(losses))
            seen += len(losses)

        history.append({"epoch": epoch, "mean_ges_loss": epoch_loss / max(seen, 1),
                        "train_samples": seen, "train_update_queries": black_box.train_update_queries})

    # Attacks are generated only after training and only from held-out validation images.
    denoiser.eval()
    eval_totals = {"clean_correct": 0, "defended_clean_correct": 0, "count": 0}
    attack_totals = {name: {"raw_success": 0, "defended_success": 0, "clean_correct": 0}
                     for name in ("fgsm", "pgd", "deepfool")}
    with torch.no_grad():
        for clean, labels in eval_loader:
            clean, labels = clean.to(device), labels.to(device)
            raw = black_box.query(clean, purpose="eval").argmax(1)
            defended = black_box.query(denoiser(clean), purpose="eval").argmax(1)
            clean_correct = raw == labels
            eval_totals["clean_correct"] += int(clean_correct.sum().item())
            eval_totals["defended_clean_correct"] += int((defended == labels).sum().item())
            eval_totals["count"] += labels.numel()
            for name, totals in attack_totals.items():
                attacked = adversarial_attack(clean, labels, surrogate, name)
                raw_attack = black_box.query(attacked, purpose="eval").argmax(1)
                defended_attack = black_box.query(denoiser(attacked), purpose="eval").argmax(1)
                totals["raw_success"] += int(((raw_attack != labels) & clean_correct).sum().item())
                totals["defended_success"] += int(((defended_attack != labels) & clean_correct).sum().item())
                totals["clean_correct"] += int(clean_correct.sum().item())

    n_eval = max(eval_totals["count"], 1)
    evaluation = {
        "validation_samples": eval_totals["count"],
        "clean_accuracy": eval_totals["clean_correct"] / n_eval,
        "denoised_clean_accuracy": eval_totals["defended_clean_correct"] / n_eval,
        "attack_success_rate": {
            name: {"without_defense": row["raw_success"] / max(row["clean_correct"], 1),
                   "with_defense": row["defended_success"] / max(row["clean_correct"], 1),
                   "clean_correct_denominator": row["clean_correct"]}
            for name, row in attack_totals.items()
        },
        "eval_queries": black_box.eval_queries,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": denoiser.cpu().state_dict(), "architecture": "DnCNN",
                "image_size": args.image_size, "dataset": args.dataset,
                "train_split_sha256": split_hash(train_items),
                "used_train_split_sha256": split_hash(used_train_items),
                "used_train_samples": len(used_train_items), "seed": args.seed,
                "training_data": "clean only; attacks are evaluation only",
                "history": history, "evaluation": evaluation}, args.output)
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps({"checkpoint": str(args.output.resolve()),
        "architecture": "DnCNN", "dataset": args.dataset, "class_names": class_names,
        "image_size": args.image_size, "train_split_sha256": split_hash(train_items),
        "used_train_split_sha256": split_hash(used_train_items),
        "used_train_samples": len(used_train_items), "seed": args.seed,
        "training_data": "clean only; attacks are evaluation only",
        "P": args.P, "sigma": args.sigma, "alpha": args.alpha,
        "train_update_queries": black_box.train_update_queries,
        "eval_queries": black_box.eval_queries, "history": history,
        "evaluation": evaluation}, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.output.resolve()), "metadata": str(metadata_path.resolve()),
                      "history": history, "black_box_update_queries": black_box.train_update_queries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
