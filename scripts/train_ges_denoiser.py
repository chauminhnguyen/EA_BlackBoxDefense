"""Train a DnCNN purifier with surrogate-guided black-box GES."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_medical_classifier.train import ImageList, discover_dataset, make_model, split_class_files, split_hash
from src.attacks import adversarial_attack
from src.classifier import (BlackBoxClassifier, NormalizedClassifier,
                            assert_distinct_classifiers, surrogate_gradient)
from src.denoiser import Denoiser
from src.ges import GES


def resolve_path(path: Path, *, must_exist: bool) -> Path:
    """Resolve repo paths and the Kaggle model dataset layout shown by the user."""
    path = path.expanduser()
    if not must_exist and not path.is_absolute():
        return (ROOT / path).resolve()
    candidates = [path] if path.is_absolute() else [path, ROOT / path]
    kaggle_root = Path(os.environ.get(
        "EA_KAGGLE_MODEL_ROOT",
        "/kaggle/input/models/crylake157/medical-trained-model/pytorch/default/1",
    ))
    if not path.is_absolute():
        relative = path
        if relative.parts and relative.parts[0] == "trained_models":
            relative = Path(*relative.parts[1:])
        kaggle_candidate = kaggle_root / relative
        candidates.append(kaggle_candidate)
        if kaggle_candidate.suffix.lower() in {".zip", ".pth", ".pt"}:
            candidates.append(kaggle_candidate.with_suffix(""))
            candidates.append(kaggle_candidate.with_suffix("") / kaggle_candidate.stem)
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.exists() or not must_exist:
            return candidate
    searched = ", ".join(str(candidate.resolve()) for candidate in candidates)
    raise FileNotFoundError(f"Path not found: {path}. Checked: {searched}")


def checkpoint_state(path: Path) -> tuple[dict, dict | None]:
    """Load a checkpoint file or a Kaggle-extracted PyTorch ZIP directory."""
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
    elif path.exists():
        data_files = [path / "data.pkl"] if (path / "data.pkl").is_file() else list(path.rglob("data.pkl"))
        if not data_files:
            raise FileNotFoundError(f"No checkpoint file or extracted data.pkl found under {path}")
        archive_root = data_files[0].parent
        with tempfile.TemporaryDirectory(prefix="ea_checkpoint_") as temp_dir:
            rebuilt = Path(temp_dir) / "checkpoint.zip"
            with zipfile.ZipFile(rebuilt, "w", compression=zipfile.ZIP_STORED) as archive:
                for member in archive_root.rglob("*"):
                    if member.is_file():
                        archive.write(
                            member,
                            (Path(archive_root.name) / member.relative_to(archive_root)).as_posix(),
                        )
            payload = torch.load(rebuilt, map_location="cpu", weights_only=False)
    else:
        raise FileNotFoundError(path)

    metadata = payload if isinstance(payload, dict) else None
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        state = payload["state_dict"]
    elif isinstance(payload, dict) and isinstance(payload.get("model_state_dict"), dict):
        state = payload["model_state_dict"]
    elif isinstance(payload, dict) and all(torch.is_tensor(value) for value in payload.values()):
        state = payload
    else:
        raise TypeError(f"Unsupported checkpoint contents in {path}")
    return {key.removeprefix("module."): value for key, value in state.items()}, metadata


def load_classifier(path: Path, num_classes: int, architecture: str | None = None):
    state, metadata = checkpoint_state(path)
    architecture = architecture or (
        metadata.get("architecture", metadata.get("model_name", "resnet18"))
        if isinstance(metadata, dict) else "resnet18"
    )
    model = make_model(num_classes=num_classes, pretrained=False, architecture=architecture)
    model.load_state_dict(state, strict=True)
    return NormalizedClassifier(model).eval(), metadata


def evaluate_denoiser(denoiser, eval_loader, surrogate, black_box, device, attack_names):
    denoiser.eval()
    eval_totals = {"clean_correct": 0, "defended_clean_correct": 0, "count": 0}
    attack_totals = {name: {"raw_success": 0, "defended_success": 0, "clean_correct": 0}
                     for name in attack_names}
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
    return {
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
    parser.add_argument("--epochs", type=int, default=20,
                        help="Total target epoch, including epochs already present in --resume")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Optional saved DnCNN checkpoint to continue from")
    parser.add_argument("--P", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--eval-attacks", nargs="+",
                        choices=("fgsm", "pgd", "deepfool"),
                        default=("fgsm", "pgd", "deepfool"),
                        help="Attacks to run on held-out validation data after training")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--gpu-ids", type=str, default=None,
                        help="Comma-separated CUDA device IDs; default uses all visible GPUs")
    args = parser.parse_args()
    if (args.max_train_samples < 0 or args.max_eval_samples < 0 or args.batch_size < 1
            or args.epochs < 1 or args.eval_every < 1):
        parser.error("sample caps must be nonnegative; batch and epoch counts must be positive")
    args.black_box_checkpoint = resolve_path(args.black_box_checkpoint, must_exist=True)
    args.surrogate_checkpoint = resolve_path(args.surrogate_checkpoint, must_exist=True)
    args.input_dir = resolve_path(args.input_dir, must_exist=True)
    resume_metadata = {}
    if args.resume is not None:
        args.resume = resolve_path(args.resume, must_exist=True)
        resume_sidecar = args.resume.with_suffix(".json")
        if resume_sidecar.is_file():
            resume_metadata = json.loads(resume_sidecar.read_text(encoding="utf-8"))
    args.P = args.P if args.P is not None else int(resume_metadata.get("P", 16))
    args.sigma = args.sigma if args.sigma is not None else float(resume_metadata.get("sigma", 0.05))
    args.alpha = args.alpha if args.alpha is not None else float(resume_metadata.get("alpha", 0.5))
    args.output = resolve_path(args.output, must_exist=False)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite denoiser output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    dataset_name = "Kidney Cancer" if args.dataset == "kidney" else "Chest Cancer"
    _, class_files = discover_dataset(dataset_name, args.input_dir)
    class_names, train_items, val_items, _, _ = split_class_files(class_files, args.split_seed, 0.2)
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
    expected_split_hash = split_hash(train_items)
    recorded_split_hash = surrogate_meta.get("training_split_sha256") if surrogate_meta else None
    if recorded_split_hash != expected_split_hash:
        # The stored hash includes absolute paths, which naturally change between
        # Windows and Kaggle mounts. Same deterministic seed and split size allow
        # this relocation; a different or missing seed remains an error.
        recorded_seed = surrogate_meta.get("split_seed") if surrogate_meta else None
        recorded_train_count = surrogate_meta.get("train_count") if surrogate_meta else None
        if recorded_seed != args.split_seed:
            raise AssertionError(
                "Surrogate split hash differs and its split_seed does not match "
                f"the requested seed {args.split_seed}; refusing to use it."
            )
        if recorded_train_count is not None and int(recorded_train_count) != len(train_items):
            raise AssertionError(
                "Surrogate and current black-box training split sizes differ; refusing to use it."
            )
        print(
            "WARNING: surrogate split hash differs because it contains mount-specific "
            "absolute paths; matching split seed/count accepted for this relocation."
        )

    if torch.cuda.is_available():
        available_gpus = torch.cuda.device_count()
        gpu_ids = (
            list(range(available_gpus))
            if args.gpu_ids is None
            else [int(value.strip()) for value in args.gpu_ids.split(",") if value.strip()]
        )
        if not gpu_ids or any(gpu_id < 0 or gpu_id >= available_gpus for gpu_id in gpu_ids):
            parser.error(f"--gpu-ids must refer to visible CUDA devices 0..{available_gpus - 1}")
        device = torch.device(f"cuda:{gpu_ids[0]}")
        torch.cuda.set_device(device)
        print(f"Training devices: {', '.join(f'cuda:{gpu_id}' for gpu_id in gpu_ids)}")
    else:
        if args.gpu_ids is not None:
            parser.error("--gpu-ids was set but CUDA is unavailable")
        gpu_ids = []
        device = torch.device("cpu")
        print("Training device: cpu")

    denoiser = Denoiser().to(device)
    resume_payload = None
    if args.resume is not None:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_state = resume_payload.get("model_state", resume_payload.get("state_dict"))
        if not isinstance(resume_state, dict):
            raise ValueError(f"Resume checkpoint has no model_state: {args.resume}")
        resume_state = {key.removeprefix("module."): value for key, value in resume_state.items()}
        denoiser.load_state_dict(resume_state, strict=True)
        print(f"Resuming DnCNN weights from {args.resume}")
    black_box_model = black_box_model.to(device)
    surrogate = surrogate.to(device)
    if len(gpu_ids) > 1:
        denoiser = torch.nn.DataParallel(denoiser, device_ids=gpu_ids, output_device=gpu_ids[0])
        black_box_model = torch.nn.DataParallel(
            black_box_model, device_ids=gpu_ids, output_device=gpu_ids[0]
        )
        # surrogate_gradient uses autograd.grad w.r.t. a single input. Keep this
        # frozen model on the primary GPU; DataParallel replica broadcasts can
        # fail in that input-gradient path (and batch size is one per GES guide).
        print("Surrogate input-gradient model stays on the primary GPU.")
    black_box = BlackBoxClassifier(black_box_model)
    surrogate = surrogate.eval()
    for parameter in surrogate.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=1e-4)
    if resume_payload is not None and isinstance(resume_payload.get("optimizer_state"), dict):
        optimizer.load_state_dict(resume_payload["optimizer_state"])
    elif resume_payload is not None:
        print("Resume checkpoint has no optimizer state; starting AdamW state fresh.")
    ges = GES(P=args.P, sigma=args.sigma, alpha=args.alpha, k=1, beta=1.0, seed=args.seed)

    history = list(resume_payload.get("history", [])) if resume_payload is not None else []
    evaluation_history = list(resume_metadata.get("evaluation_history", []))
    if not evaluation_history and isinstance(resume_metadata.get("evaluation"), dict):
        evaluation_history.append({"epoch": len(history), "metrics": resume_metadata["evaluation"]})
    unguided_fallback_samples = int(
        resume_payload.get("unguided_fallback_samples", 0)
    ) if resume_payload is not None else 0
    prior_train_update_queries = int(
        resume_metadata.get("train_update_queries", 0)
    ) if resume_payload is not None else 0
    start_epoch = len(history)
    if start_epoch >= args.epochs:
        raise ValueError(f"Checkpoint already has {start_epoch} epochs; target is {args.epochs}")
    for epoch in range(start_epoch + 1, args.epochs + 1):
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
                if torch.isfinite(guide).all() and guide.norm() > 1e-10:
                    sample_ges = ges
                    sample_ges.update_subspace(guide)
                else:
                    # A saturated/degenerate surrogate gradient carries no direction.
                    # Use plain ES for this sample instead of fabricating a guide.
                    sample_ges = GES(
                        P=args.P, sigma=args.sigma, alpha=1.0, k=1, beta=1.0,
                        seed=args.seed + 1_000_003 * (seen + index + 1),
                    )
                    unguided_fallback_samples += 1
                g_x, estimate_loss = sample_ges.estimate(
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
                        "train_samples": seen,
                        "train_update_queries": prior_train_update_queries + black_box.train_update_queries})
        history[-1]["unguided_fallback_samples"] = unguided_fallback_samples
        print(
            f"Epoch {epoch}/{args.epochs}: mean_ges_loss={history[-1]['mean_ges_loss']:.6f}; "
            f"fallback_samples_total={unguided_fallback_samples}; "
            f"update_queries_total={prior_train_update_queries + black_box.train_update_queries}",
            flush=True,
        )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            evaluation_row = {
                "epoch": epoch,
                "metrics": evaluate_denoiser(
                    denoiser, eval_loader, surrogate, black_box, device, args.eval_attacks
                ),
            }
            evaluation_history.append(evaluation_row)
            print(f"Validation at epoch {epoch}: {json.dumps(evaluation_row['metrics'])}", flush=True)
            checkpoint_path = (
                args.output if epoch == args.epochs else
                args.output.with_name(f"{args.output.stem}_epoch_{epoch:02d}{args.output.suffix}")
            )
            if checkpoint_path.exists():
                raise FileExistsError(f"Refusing to overwrite checkpoint: {checkpoint_path}")
            total_at_checkpoint = prior_train_update_queries + black_box.train_update_queries
            payload = {
                "model_state": {key: value.detach().cpu() for key, value in denoiser.state_dict().items()},
                "architecture": "DnCNN", "image_size": args.image_size, "dataset": args.dataset,
                "train_split_sha256": split_hash(train_items),
                "used_train_split_sha256": split_hash(used_train_items),
                "surrogate_recorded_train_split_sha256": recorded_split_hash,
                "surrogate_split_hash_portable_match": recorded_split_hash == expected_split_hash,
                "split_seed": args.split_seed, "used_train_samples": len(used_train_items),
                "seed": args.seed, "training_data": "clean only; attacks are evaluation only",
                "unguided_fallback_samples": unguided_fallback_samples,
                "train_update_queries": total_at_checkpoint,
                "optimizer_state": optimizer.state_dict(), "history": history,
                "evaluation_history": evaluation_history,
                "ges_config": {"P": args.P, "sigma": args.sigma, "alpha": args.alpha},
            }
            torch.save(payload, checkpoint_path)
            checkpoint_metadata = {
                "checkpoint": str(checkpoint_path.resolve()),
                "architecture": "DnCNN", "dataset": args.dataset, "class_names": class_names,
                "image_size": args.image_size, "train_split_sha256": split_hash(train_items),
                "used_train_split_sha256": split_hash(used_train_items),
                "surrogate_recorded_train_split_sha256": recorded_split_hash,
                "surrogate_split_hash_portable_match": recorded_split_hash == expected_split_hash,
                "split_seed": args.split_seed, "used_train_samples": len(used_train_items),
                "seed": args.seed, "training_data": "clean only; attacks are evaluation only",
                "unguided_fallback_samples": unguided_fallback_samples,
                "P": args.P, "sigma": args.sigma, "alpha": args.alpha,
                "train_update_queries": total_at_checkpoint,
                "eval_queries": black_box.eval_queries,
                "history": history, "evaluation_history": evaluation_history,
                "evaluation": evaluation_row["metrics"],
            }
            checkpoint_path.with_suffix(".json").write_text(
                json.dumps(checkpoint_metadata, indent=2), encoding="utf-8"
            )
            print(f"Saved checkpoint: {checkpoint_path}", flush=True)

    evaluation = evaluation_history[-1]["metrics"] if evaluation_history else {}
    total_update_queries = prior_train_update_queries + black_box.train_update_queries
    metadata_path = args.output.with_suffix(".json")

    print(json.dumps({"checkpoint": str(args.output.resolve()), "metadata": str(metadata_path.resolve()),
                      "history": history, "evaluation_history": evaluation_history,
                      "total_black_box_update_queries": total_update_queries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
