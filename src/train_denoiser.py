import json
import random
import argparse
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from kaggle_medical_classifier.train import (
    ImageList,
    discover_dataset,
    make_model,
    split_class_files,
    split_hash,
)
from src.attacks import add_patch_attack, adversarial_attack
from src.classifier import (
    BlackBoxClassifier,
    NormalizedClassifier,
    assert_distinct_classifiers,
    surrogate_gradient,
)
from src.denoiser import Denoiser
from src.ges import GES
from src.zip_purifier import ZipPurifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cross_entropy_none(probabilities: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = probabilities.clamp_min(1e-8)
    return -torch.log(probabilities.gather(1, targets.view(-1, 1))).reshape(-1)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().reshape(-1)
    b = b.detach().reshape(-1)
    denominator = a.norm() * b.norm()
    if denominator <= 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / denominator.item())


def mix_clean_attacked(
    batch: tuple[torch.Tensor, torch.Tensor],
    attack_ratio: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError("attack_ratio must be in [0, 1]")
    # DECISION D4: default clean/attacked composition is 50/50.
    attack_count = int(round(x.shape[0] * attack_ratio))
    attacked = add_patch_attack(x[:attack_count], patch_size=4, value=1.0)
    mixed = torch.cat((attacked, x[attack_count:].clone()), dim=0)
    return mixed, y


def mix_with_surrogate_attack(
    batch: tuple[torch.Tensor, torch.Tensor],
    surrogate: nn.Module,
    attack_ratio: float = 0.5,
    attack_type: str = "fgsm",
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError("attack_ratio must be in [0, 1]")
    if attack_type not in {"fgsm", "pgd", "deepfool"}:
        raise ValueError("attack_type must be fgsm, pgd, or deepfool")
    attack_count = int(round(x.shape[0] * attack_ratio))
    if attack_count == 0:
        return x.clone(), y
    attacked = adversarial_attack(
        x[:attack_count], y[:attack_count], surrogate, attack_type
    )
    mixed = torch.cat((attacked, x[attack_count:].clone()), dim=0)
    return mixed, y


def save_checkpoint(
    path: str,
    denoiser: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    ges_queries: int,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": denoiser.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "ges_queries": ges_queries,
        },
        target,
    )


def resume_checkpoint(
    path: str,
    denoiser: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device)
    denoiser.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    return int(payload.get("epoch", 0)), int(payload.get("ges_queries", 0))


def train_epoch(
    denoiser: nn.Module,
    surrogate: nn.Module,
    black_box: BlackBoxClassifier,
    zip_purifier,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    ges: GES,
    attack_ratio: float = 0.5,
    recon_weight: float = 0.0,
    x_clean_for_recon: bool = False,
    log_path: Optional[str] = None,
    epoch: int = 0,
    attack_type: Optional[str] = None,
) -> dict:
    denoiser.train()
    surrogate.eval()
    loss_total = 0.0
    cosine_total = 0.0
    ges_norm_total = 0.0
    recon_norm_total = 0.0
    update_start = black_box.train_update_queries
    log_start = black_box.train_log_queries

    for batch in loader:
        x_clean, targets = batch
        x_clean = x_clean.to(next(denoiser.parameters()).device)
        targets = targets.to(x_clean.device)
        if attack_type is None:
            mixed, targets = mix_clean_attacked((x_clean, targets), attack_ratio)
        else:
            mixed, targets = mix_with_surrogate_attack(
                (x_clean, targets), surrogate, attack_ratio, attack_type
            )

        with torch.no_grad():
            x_zip = zip_purifier.purify(mixed)

        x_purified = denoiser(x_zip)
        batch_gx = []
        batch_cosine = []

        for sample_index in range(x_purified.shape[0]):
            x_sample = x_purified[sample_index : sample_index + 1]
            y_sample = targets[sample_index : sample_index + 1]
            g_surrogate = surrogate_gradient(surrogate, x_sample, y_sample)
            ges.update_subspace(g_surrogate)
            g_x, _ = ges.estimate(
                x_sample,
                y_sample,
                black_box,
                cross_entropy_none,
            )
            batch_gx.append(g_x)
            batch_cosine.append(cosine(g_x, g_surrogate))

        g_x_batch = torch.cat(batch_gx, dim=0)
        cosine_total += sum(batch_cosine)
        ges_norm_total += float(g_x_batch.detach().flatten(1).norm(dim=1).mean().item())
        probabilities = black_box.query(x_purified.detach(), purpose="train_log")
        ce_loss = F.cross_entropy(probabilities, targets, reduction="mean")
        # DECISION D3: CE versus label is the GES objective; MSE is an optional term.
        recon_loss = F.mse_loss(x_purified, x_clean[: x_purified.shape[0]])
        (recon_gradient,) = torch.autograd.grad(
            recon_loss, x_purified, retain_graph=True
        )
        recon_norm_total += float(
            recon_gradient.detach().flatten(1).norm(dim=1).mean().item()
        )

        loss = ce_loss + recon_weight * recon_loss
        loss_total += float(loss.detach().item())

        optimizer.zero_grad(set_to_none=True)
        # DECISION H: combine GES and reconstruction image gradients before one backward.
        image_gradient = g_x_batch / x_purified.shape[0]
        if recon_weight > 0.0:
            image_gradient = image_gradient + recon_weight * recon_gradient
        torch.autograd.backward(x_purified, grad_tensors=image_gradient)
        optimizer.step()

    result = {
        "epoch": epoch,
        "train_loss": loss_total / max(len(loader), 1),
        "loss": loss_total / max(len(loader), 1),
        "train_update_queries": black_box.train_update_queries - update_start,
        "train_log_queries": black_box.train_log_queries - log_start,
        "ges_surrogate_cosine": cosine_total / max(len(loader.dataset) if hasattr(loader, "dataset") else 1, 1),
        "ges_gradient_norm": ges_norm_total / max(len(loader), 1),
        "reconstruction_gradient_norm_unweighted": recon_norm_total / max(len(loader), 1),
        "reconstruction_weight": recon_weight,
    }
    if log_path is not None:
        with Path(log_path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
    return result


@torch.no_grad()
def evaluate_epoch(
    denoiser: nn.Module,
    surrogate: nn.Module,
    black_box: BlackBoxClassifier,
    zip_purifier,
    loader: Iterable,
    attack_type: str = "fgsm",
) -> dict:
    """Evaluate clean and surrogate-attacked validation images once per epoch."""
    denoiser.eval()
    clean_correct = attacked_correct = total = 0
    for images, targets in loader:
        device = next(denoiser.parameters()).device
        images, targets = images.to(device), targets.to(device)
        clean_purified = denoiser(zip_purifier.purify(images))
        clean_probs = black_box.query(clean_purified, purpose="eval")
        attacked = adversarial_attack(images, targets, surrogate, attack_type)
        attacked_purified = denoiser(zip_purifier.purify(attacked))
        attacked_probs = black_box.query(attacked_purified, purpose="eval")
        clean_correct += int((clean_probs.argmax(1) == targets).sum().item())
        attacked_correct += int((attacked_probs.argmax(1) == targets).sum().item())
        total += targets.numel()
    return {
        "clean_accuracy": clean_correct / max(total, 1),
        "attacked_accuracy": attacked_correct / max(total, 1),
        "eval_queries": 2 * total,
        "validation_samples": total,
        "validation_attack": attack_type,
    }


def _load_state_dict(path: Path) -> tuple[dict, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Classifier checkpoint must be a mapping: {path}")
    state = payload.get("state_dict", payload.get("model_state_dict"))
    if state is None and all(torch.is_tensor(value) for value in payload.values()):
        state = payload
    if not isinstance(state, dict):
        raise TypeError(f"Classifier checkpoint has no state_dict: {path}")
    return {key.removeprefix("module."): value for key, value in state.items()}, payload


def train_dataset(args) -> Path:
    dataset_name = "Kidney Cancer" if args.dataset == "kidney" else "Chest Cancer"
    root, class_files = discover_dataset(dataset_name, Path(args.input_dir))
    class_names, train_items, validation_items, _, _ = split_class_files(
        class_files, args.split_seed, args.val_fraction
    )
    train_split_hash = split_hash(train_items)
    validation_split_hash = split_hash(validation_items)
    if args.max_train_samples is not None:
        train_items = train_items[: args.max_train_samples]
    if args.validation_samples is not None:
        validation_items = validation_items[: args.validation_samples]

    black_box_checkpoint = Path(args.black_box_checkpoint)
    surrogate_checkpoint = Path(args.surrogate_checkpoint)
    diffusion_checkpoint = Path(args.diffusion_checkpoint)
    for path in (black_box_checkpoint, surrogate_checkpoint, diffusion_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir = Path(args.output_dir) / args.dataset
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite denoiser output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose((
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ))
    train_loader = DataLoader(
        ImageList(train_items, transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(
        ImageList(validation_items, transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    black_state, black_metadata = _load_state_dict(black_box_checkpoint)
    black_model = make_model(len(class_names), pretrained=False, architecture="resnet18")
    black_model.load_state_dict(black_state, strict=True)
    black_box = BlackBoxClassifier(NormalizedClassifier(black_model))

    surrogate_state, surrogate_metadata = _load_state_dict(surrogate_checkpoint)
    surrogate_architecture = surrogate_metadata.get("architecture", "resnet18")
    surrogate_model = make_model(
        len(class_names), pretrained=False, architecture=surrogate_architecture
    )
    surrogate_model.load_state_dict(surrogate_state, strict=True)
    surrogate = NormalizedClassifier(surrogate_model).eval()
    assert_distinct_classifiers(
        black_box.model,
        surrogate,
        str(black_box_checkpoint),
        str(surrogate_checkpoint),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    denoiser = Denoiser(depth=args.depth, n_channels=args.channels).to(device)
    black_box.model.to(device)
    surrogate.to(device)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=args.learning_rate)
    ges = GES(
        P=args.ges_P,
        sigma=args.ges_sigma,
        alpha=args.ges_alpha,
        k=1,
        beta=args.ges_beta,
        seed=args.seed,
    )
    zip_purifier = ZipPurifier(
        diffusion_checkpoint=str(diffusion_checkpoint),
        cache_dir=str(output_dir / "zip-cache"),
        timesteps=args.zip_timesteps,
        diffusion_timesteps=args.diffusion_timesteps,
        eta=args.zip_eta,
        scale=args.zip_scale,
        travel_length=args.travel_length,
        travel_repeat=args.travel_repeat,
        device=device,
    )

    black_box.reset_query_count()
    history = []
    best_accuracy = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(
            denoiser,
            surrogate,
            black_box,
            zip_purifier,
            train_loader,
            optimizer,
            ges,
            attack_ratio=args.attack_ratio,
            recon_weight=args.recon_weight,
            epoch=epoch,
            attack_type=args.train_attack,
        )
        eval_start = black_box.eval_queries
        val_metrics = evaluate_epoch(
            denoiser,
            surrogate,
            black_box,
            zip_purifier,
            validation_loader,
            attack_type=args.validation_attack,
        )
        val_metrics["eval_queries"] = black_box.eval_queries - eval_start
        row = {**train_metrics, **val_metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        with (output_dir / "training.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if row["attacked_accuracy"] > best_accuracy:
            best_accuracy = row["attacked_accuracy"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in denoiser.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("No denoiser epoch completed")
    metadata = {
        "dataset": dataset_name,
        "architecture": "DnCNN residual denoiser",
        "depth": args.depth,
        "channels": args.channels,
        "seed": args.seed,
        "image_size": args.image_size,
        "train_split_sha256": train_split_hash,
        "validation_split_sha256": validation_split_hash,
        "train_samples_used": len(train_items),
        "validation_samples_used": len(validation_items),
        "training_attack": args.train_attack,
        "validation_attack": args.validation_attack,
        "black_box_checkpoint": str(black_box_checkpoint.resolve()),
        "surrogate_checkpoint": str(surrogate_checkpoint.resolve()),
        "diffusion_checkpoint": str(diffusion_checkpoint.resolve()),
        "ges": {
            "P": args.ges_P,
            "sigma": args.ges_sigma,
            "alpha": args.ges_alpha,
            "k": 1,
            "beta": args.ges_beta,
        },
        "zip": {
            "timesteps": args.zip_timesteps,
            "diffusion_timesteps": args.diffusion_timesteps,
            "eta": args.zip_eta,
            "scale": args.zip_scale,
            "travel_length": args.travel_length,
            "travel_repeat": args.travel_repeat,
        },
        "history": history,
    }
    torch.save(
        {"state_dict": best_state, "metadata": metadata},
        output_dir / "best_model.pth",
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved GES denoiser checkpoint to {output_dir / 'best_model.pth'}", flush=True)
    return output_dir / "best_model.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DnCNN denoiser with GES.")
    parser.add_argument("--dataset", choices=("kidney", "chest"), required=True)
    parser.add_argument("--input-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--black-box-checkpoint", type=Path)
    parser.add_argument("--surrogate-checkpoint", type=Path)
    parser.add_argument("--diffusion-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("trained_models/medical-denoiser-ges"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--depth", type=int, default=17)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--attack-ratio", type=float, default=0.5)
    parser.add_argument("--train-attack", choices=("fgsm", "pgd", "deepfool"), default="fgsm")
    parser.add_argument("--validation-attack", choices=("fgsm", "pgd", "deepfool"), default="fgsm")
    parser.add_argument("--recon-weight", type=float, default=0.0)
    parser.add_argument("--ges-P", type=int, default=16)
    parser.add_argument("--ges-sigma", type=float, default=0.05)
    parser.add_argument("--ges-alpha", type=float, default=0.5)
    parser.add_argument("--ges-beta", type=float, default=1.0)
    parser.add_argument("--zip-timesteps", type=int, default=20)
    parser.add_argument("--diffusion-timesteps", type=int, default=1000)
    parser.add_argument("--zip-eta", type=float, default=1.0)
    parser.add_argument("--zip-scale", type=int, default=2)
    parser.add_argument("--travel-length", type=int, default=1)
    parser.add_argument("--travel-repeat", type=int, default=1)
    args = parser.parse_args()

    default_root = Path("trained_models")
    suffix = "kidney-cancer" if args.dataset == "kidney" else "chest-cancer"
    if args.black_box_checkpoint is None:
        args.black_box_checkpoint = default_root / "medical-classifier" / suffix / "best_model.zip"
    if args.surrogate_checkpoint is None:
        arch_prefix = "kidney-primary-densenet121" if args.dataset == "kidney" else "chest-primary-densenet121"
        args.surrogate_checkpoint = (
            default_root / "medical-surrogates" / arch_prefix / f"{args.dataset}_cancer" / "best_model.pth"
        )
    if args.diffusion_checkpoint is None:
        model_name = "network-snapshot-001802.pkl" if args.dataset == "kidney" else "network-snapshot-001903.pkl"
        args.diffusion_checkpoint = default_root / "medical-diffusion" / suffix / model_name
    if args.epochs < 1 or args.batch_size < 1 or args.ges_P < 1:
        parser.error("epochs, batch-size, and GES P must be positive")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        parser.error("max-train-samples must be positive")
    if args.validation_samples is not None and args.validation_samples < 1:
        parser.error("validation-samples must be positive")
    if not 0.0 <= args.attack_ratio <= 1.0:
        parser.error("attack-ratio must be in [0, 1]")
    set_seed(args.seed)
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}", flush=True)
    train_dataset(args)


if __name__ == "__main__":
    main()
