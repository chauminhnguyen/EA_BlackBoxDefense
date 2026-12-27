from pathlib import Path

import torch
from torch import nn


class NormalizedClassifier(nn.Module):
    """Classifier adapter that accepts images in [0, 1] pixel space."""

    def __init__(
        self,
        model: nn.Module,
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] = (0.229, 0.224, 0.225),
    ):
        super().__init__()
        if len(mean) != len(std) or not mean or any(value <= 0 for value in std):
            raise ValueError("mean and std must have matching channels and positive std")
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.mean.shape[1]:
            raise ValueError("NormalizedClassifier expects BCHW input with configured channels")
        normalized = (x - self.mean.to(dtype=x.dtype)) / self.std.to(dtype=x.dtype)
        return self.model(normalized)


class BlackBoxClassifier:
    """Frozen probabilistic black-box interface. GES may only use this wrapper."""

    def __init__(self, model: nn.Module, clamp_queries: bool = False):
        self.model = model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.clamp_queries = bool(clamp_queries)
        self.query_count = 0
        self.train_update_queries = 0
        self.train_log_queries = 0
        self.eval_queries = 0

    def reset_query_count(self) -> None:
        self.query_count = 0
        self.train_update_queries = 0
        self.train_log_queries = 0
        self.eval_queries = 0

    @torch.no_grad()
    def query(self, x: torch.Tensor, purpose: str = "eval") -> torch.Tensor:
        if not torch.is_tensor(x) or x.ndim not in (3, 4):
            raise ValueError("Classifier input must be a CHW or BCHW tensor")
        if not x.is_floating_point():
            raise TypeError("Classifier input must have a floating-point dtype")
        if not torch.isfinite(x).all():
            raise ValueError("Classifier input contains non-finite values")
        if purpose not in {"train_update", "train_log", "eval"}:
            raise ValueError("purpose must be train_update, train_log, or eval")
        batched = x.unsqueeze(0) if x.ndim == 3 else x
        if self.clamp_queries:
            batched = batched.clamp(0.0, 1.0)
        logits = self.model(batched)
        if not torch.is_tensor(logits) or logits.ndim != 2:
            raise ValueError("Classifier must return a BxC tensor of logits")
        if logits.shape[0] != batched.shape[0] or logits.shape[1] < 2:
            raise ValueError("Classifier output must have matching batch size and >=2 classes")
        if not logits.is_floating_point() or not torch.isfinite(logits).all():
            raise ValueError("Classifier logits must be finite floating-point values")
        probabilities = torch.softmax(logits, dim=-1)
        if probabilities.requires_grad:
            raise RuntimeError("Black-box probabilities must not require gradients")
        count = int(batched.shape[0])
        self.query_count += count
        setattr(self, f"{purpose}_queries", getattr(self, f"{purpose}_queries") + count)
        return probabilities

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.query(x)


def surrogate_gradient(
    surrogate: nn.Module,
    x_purified: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute CE gradient only on a separate white-box surrogate."""
    surrogate.eval()
    for parameter in surrogate.parameters():
        parameter.requires_grad_(False)
    surrogate_input = x_purified.detach().clone().requires_grad_(True)
    logits = surrogate(surrogate_input)
    loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
    (gradient,) = torch.autograd.grad(loss, surrogate_input)
    return gradient.detach()


def assert_distinct_classifiers(
    black_box: nn.Module,
    surrogate: nn.Module,
    black_box_checkpoint: str,
    surrogate_checkpoint: str,
) -> None:
    """Reject shared checkpoint paths and identical loaded model weights."""
    black_path = Path(black_box_checkpoint).expanduser().resolve()
    surrogate_path = Path(surrogate_checkpoint).expanduser().resolve()
    if black_path == surrogate_path:
        raise ValueError("Black-box and surrogate checkpoint paths must differ")
    black_state = black_box.state_dict()
    surrogate_state = surrogate.state_dict()
    if black_state.keys() == surrogate_state.keys():
        same = all(
            torch.equal(black_state[name].detach().cpu(), surrogate_state[name].detach().cpu())
            for name in black_state
        )
        if same:
            raise ValueError("Black-box and surrogate loaded weights must differ")


def load_surrogate_checkpoint(surrogate: nn.Module, checkpoint: str) -> nn.Module:
    from pathlib import Path

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict):
        raise TypeError("Surrogate checkpoint must contain a state_dict")
    try:
        surrogate.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        normalized = {key.removeprefix("module."): value for key, value in state_dict.items()}
        surrogate.load_state_dict(normalized, strict=True)
    surrogate.eval()
    return surrogate
