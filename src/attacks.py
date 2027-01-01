import torch
import torch.nn.functional as F


def add_patch_attack(
    x: torch.Tensor,
    patch_size: int = 4,
    value: float = 1.0,
) -> torch.Tensor:
    """Add a deterministic small bright square trigger in the bottom-right corner."""
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    if not 0.0 <= value <= 1.0:
        raise ValueError("value must be in [0, 1]")
    if x.ndim not in (3, 4):
        raise ValueError("x must have CHW or BCHW shape")
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    attacked = x.clone()
    h = attacked.shape[-2]
    w = attacked.shape[-1]
    size = min(patch_size, h, w)
    attacked[..., h - size:h, w - size:w] = value
    return attacked.squeeze(0) if squeeze else attacked


def adversarial_attack(
    x: torch.Tensor,
    labels: torch.Tensor,
    surrogate: torch.nn.Module,
    attack_type: str,
    epsilon: float = 8.0 / 255.0,
    step_size: float = 2.0 / 255.0,
    steps: int = 10,
    max_iter: int = 50,
    overshoot: float = 0.02,
) -> torch.Tensor:
    """Generate an untargeted FGSM, PGD, or DeepFool attack on the surrogate."""
    if x.ndim != 4:
        raise ValueError("x must have BCHW shape")
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("x must contain finite floating-point image values")
    if labels.ndim != 1 or labels.shape[0] != x.shape[0]:
        raise ValueError("labels must have shape (batch_size,)")
    if attack_type not in {"fgsm", "pgd", "deepfool"}:
        raise ValueError("attack_type must be fgsm, pgd, or deepfool")
    if epsilon <= 0 or step_size <= 0 or steps < 1 or max_iter < 1 or overshoot < 0:
        raise ValueError("Attack magnitudes and iteration counts must be positive")

    surrogate.eval()
    for parameter in surrogate.parameters():
        parameter.requires_grad_(False)
    labels = labels.to(device=x.device, dtype=torch.long)
    clean = x.detach()

    if attack_type in {"fgsm", "pgd"}:
        if attack_type == "fgsm":
            candidate = clean.clone().requires_grad_(True)
            with torch.enable_grad():
                loss = F.cross_entropy(surrogate(candidate), labels, reduction="sum")
                (gradient,) = torch.autograd.grad(loss, candidate)
            return (clean + epsilon * gradient.sign()).clamp(0.0, 1.0).detach()

        # DECISION: PGD defaults to a random L-infinity start, 10 steps, eps=8/255,
        # and step_size=2/255 (user-authorized standard defaults).
        attacked = clean + torch.empty_like(clean).uniform_(-epsilon, epsilon)
        attacked = attacked.clamp(0.0, 1.0)
        for _ in range(steps):
            candidate = attacked.detach().requires_grad_(True)
            with torch.enable_grad():
                loss = F.cross_entropy(surrogate(candidate), labels, reduction="sum")
                (gradient,) = torch.autograd.grad(loss, candidate)
            attacked = candidate.detach() + step_size * gradient.sign()
            delta = (attacked - clean).clamp(-epsilon, epsilon)
            attacked = (clean + delta).clamp(0.0, 1.0)
        return attacked.detach()

    # DECISION: DeepFool defaults to 50 iterations and 0.02 overshoot.
    with torch.no_grad():
        original_classes = surrogate(clean).argmax(dim=1)
    attacked = clean.clone()
    for _ in range(max_iter):
        with torch.no_grad():
            active_indices = (surrogate(attacked).argmax(dim=1) == original_classes).nonzero().flatten()
        if active_indices.numel() == 0:
            break

        # DECISION: drop already-flipped samples each iteration. This preserves the
        # per-image DeepFool update while avoiding repeated gradients for successes.
        with torch.enable_grad():
            candidate = attacked[active_indices].detach().requires_grad_(True)
            logits = surrogate(candidate)
            original_active = original_classes[active_indices]
            rows = torch.arange(active_indices.numel(), device=x.device)
            reference_scores = logits[rows, original_active]
            (reference_gradient,) = torch.autograd.grad(
                reference_scores.sum(), candidate, retain_graph=True
            )
            best_distance = torch.full(
                (active_indices.numel(),), float("inf"), dtype=x.dtype, device=x.device
            )
            best_direction = torch.zeros_like(candidate)
            for class_index in range(logits.shape[1]):
                different = original_active != class_index
                if not different.any():
                    continue
                (class_gradient,) = torch.autograd.grad(
                    logits[different, class_index].sum(), candidate, retain_graph=True
                )
                direction = class_gradient - reference_gradient
                norm_squared = direction.flatten(1).square().sum(dim=1)
                valid = different & (norm_squared > 1e-20)
                distance = (logits[:, class_index] - reference_scores).abs() / norm_squared.clamp_min(1e-20).sqrt()
                better = valid & (distance < best_distance)
                if better.any():
                    best_distance[better] = distance[better]
                    best_direction[better] = direction[better] / norm_squared[better].view(
                        -1, *([1] * (x.ndim - 1))
                    )
            movable = torch.isfinite(best_distance)
            if not movable.any():
                break
            scale = ((1.0 + overshoot) * best_distance).view(-1, *([1] * (x.ndim - 1)))
            updated = candidate.detach()
            updated[movable] = (
                candidate.detach()[movable] + scale[movable] * best_direction[movable]
            ).clamp(0.0, 1.0)
        attacked[active_indices] = updated
    return attacked.detach()


def perturbation_metrics(clean: torch.Tensor, attacked: torch.Tensor) -> dict[str, float]:
    """Return mean per-image L2 and Linf perturbation magnitudes in pixel units."""
    if clean.shape != attacked.shape or clean.ndim < 2:
        raise ValueError("clean and attacked tensors must have identical batched shapes")
    delta = (attacked.detach() - clean.detach()).reshape(clean.shape[0], -1)
    return {
        "mean_l2": float(delta.norm(p=2, dim=1).mean().item()),
        "mean_linf": float(delta.abs().amax(dim=1).mean().item()),
    }
