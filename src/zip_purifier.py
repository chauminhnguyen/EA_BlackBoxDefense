import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn


class AveragePoolOperator:
    """Linear degradation A and pseudo-inverse A† for average pooling."""

    def __init__(self, scale: int = 2):
        if scale < 1:
            raise ValueError("scale must be positive")
        self.scale = scale

    def A(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.scale, stride=self.scale)

    def A_pinv(self, y: torch.Tensor) -> torch.Tensor:
        if self.scale == 1:
            return y
        return F.interpolate(
            y,
            scale_factor=self.scale,
            mode="nearest",
        )

    def projection(self, x: torch.Tensor) -> torch.Tensor:
        return self.A_pinv(self.A(x))


class LinearNoisePredictor(nn.Module):
    """Deterministic zero-noise model used only for checkpoint-free smoke tests."""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class EdmSnapshotAdapter(nn.Module):
    """Adapter for a local EDM EMA network used by range/null-space ZIP."""

    def __init__(self, ema_network: nn.Module):
        super().__init__()
        self.ema_network = ema_network
        self.label_dim = int(getattr(ema_network, "label_dim", 0))
        self.img_channels = int(getattr(ema_network, "img_channels", 3))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        schedule_abars = getattr(self, "_abars", None)
        if schedule_abars is None:
            raise RuntimeError("EDM adapter schedule is not initialized")
        indices = t.to(schedule_abars.device)
        abar = schedule_abars[indices].view(-1, 1, 1, 1)
        sigma = torch.sqrt(torch.clamp(1.0 - abar, min=1e-12) / torch.clamp(abar, min=1e-12))
        class_labels = None
        if self.label_dim > 0:
            class_labels = torch.zeros(
                (batch_size, self.label_dim),
                dtype=x.dtype,
                device=x.device,
            )
        denoised = self.ema_network(
            x,
            sigma.flatten(),
            class_labels=class_labels,
        )
        return (x - abar.sqrt() * denoised) / (1.0 - abar).clamp_min(1e-12).sqrt()


class ZipDiffusionSchedule:
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: Optional[torch.device] = None,
    ):
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.abars = torch.cumprod(alphas, dim=0).to(device)

    def to(self, device: torch.device) -> "ZipDiffusionSchedule":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.abars = self.abars.to(device)
        return self


def get_schedule_jump(timesteps: int, travel_length: int = 1, travel_repeat: int = 1) -> list[int]:
    """Return the bundled DDNM/RePaint schedule for the configured sampling steps."""
    if timesteps < 1 or travel_length < 1 or travel_repeat < 1:
        raise ValueError("timesteps, travel_length, and travel_repeat must be positive")
    jumps = {
        point: travel_repeat - 1
        for point in range(0, timesteps - travel_length, travel_length)
    }
    current = timesteps
    times = []
    while current >= 1:
        current -= 1
        times.append(current)
        if jumps.get(current, 0) > 0:
            jumps[current] -= 1
            for _ in range(travel_length):
                current += 1
                times.append(current)
    times.append(-1)
    if times[0] <= times[1] or times[-1] != -1:
        raise AssertionError("Invalid ZIP time-travel schedule")
    if any(abs(left - right) != 1 for left, right in zip(times[:-1], times[1:])):
        raise AssertionError("ZIP schedule must move one index per transition")
    if min(times) < -1 or max(times) > timesteps - 1:
        raise AssertionError("ZIP schedule indices are out of range")
    return times


class ZipPurifier(nn.Module):
    """DDNM-style range/null-space ZIP purifier with disk caching."""

    def __init__(
        self,
        diffusion_model: Optional[nn.Module] = None,
        diffusion_checkpoint: Optional[str] = None,
        operator: Optional[AveragePoolOperator] = None,
        cache_dir: Optional[str] = None,
        timesteps: int = 20,
        diffusion_timesteps: int = 1000,
        eta: float = 1.0,
        scale: int = 2,
        travel_length: int = 1,
        travel_repeat: int = 1,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.operator = operator or AveragePoolOperator(scale=scale)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timesteps = timesteps
        self.eta = eta
        if timesteps < 1 or diffusion_timesteps < 2 or diffusion_timesteps % timesteps:
            raise ValueError("diffusion_timesteps must be divisible by positive timesteps")
        if travel_length < 1 or travel_repeat < 1:
            raise ValueError("travel_length and travel_repeat must be positive")
        if not 0.0 <= eta <= 1.0:
            raise ValueError("eta must be in [0, 1]")
        self.travel_length = travel_length
        self.travel_repeat = travel_repeat
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.schedule = ZipDiffusionSchedule(
            diffusion_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            device=self.device,
        )
        self.diffusion_model = diffusion_model
        self.checkpoint_id = "none"

        if diffusion_checkpoint is not None:
            self.load_diffusion(diffusion_checkpoint)
        elif diffusion_model is not None:
            if isinstance(diffusion_model, EdmSnapshotAdapter):
                diffusion_model._abars = self.schedule.abars
            self.diffusion_model.to(self.device)
            self.diffusion_model.eval()

    def load_diffusion(self, checkpoint: str) -> None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Diffusion checkpoint not found: {checkpoint_path}")
        hasher = hashlib.sha256()
        with checkpoint_path.open("rb") as digest_handle:
            for chunk in iter(lambda: digest_handle.read(1024 * 1024), b""):
                hasher.update(chunk)
        self.checkpoint_id = hasher.hexdigest()
        if checkpoint_path.suffix.lower() == ".pkl":
            edm_root = checkpoint_path.parents[3] if False else None
            local_edm = Path(__file__).resolve().parents[1] / "edm"
            if str(local_edm) not in sys.path:
                sys.path.insert(0, str(local_edm))
            with checkpoint_path.open("rb") as handle:
                payload = pickle.load(handle)
            ema = payload.get("ema") if isinstance(payload, dict) else None
            if ema is None:
                raise RuntimeError("EDM snapshot does not contain an 'ema' network")
            ema.eval()
            adapter = EdmSnapshotAdapter(ema)
            adapter._abars = self.schedule.abars
            self.diffusion_model = adapter
            self.diffusion_model.to(self.device)
            self.diffusion_model.eval()
            return
        if self.diffusion_model is None:
            raise RuntimeError(
                "A diffusion model architecture is required to load a checkpoint"
            )
        payload = torch.load(checkpoint_path, map_location=self.device)
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state_dict, dict):
            raise TypeError("Diffusion checkpoint must contain a state_dict")
        try:
            self.diffusion_model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            normalized = {
                key.removeprefix("module."): value
                for key, value in state_dict.items()
            }
            self.diffusion_model.load_state_dict(normalized, strict=True)
        self.diffusion_model.to(self.device)
        self.diffusion_model.eval()

    def _cache_key(self, x: torch.Tensor) -> str:
        payload = {
            "scale": self.operator.scale,
            "timesteps": self.timesteps,
            "travel_length": self.travel_length,
            "travel_repeat": self.travel_repeat,
            "eta": self.eta,
            "diffusion_timesteps": self.schedule.timesteps,
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
            "checkpoint_id": self.checkpoint_id,
            "shape": list(x.shape),
            "tensor_sha256": hashlib.sha256(
                x.detach().cpu().numpy().tobytes()
            ).hexdigest(),
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _cache_path(self, key: str) -> Optional[Path]:
        return self.cache_dir / f"{key}.pt" if self.cache_dir is not None else None

    @torch.no_grad()
    def purify(self, x: torch.Tensor) -> torch.Tensor:
        # DECISION D2: ZIP is zero-shot and outputs are cached; no gradients are used.
        if x.ndim == 3:
            x = x.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        x = x.to(self.device)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("ZIP expects BCHW RGB images")
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError("ZIP input must be finite floating-point pixels")

        # DECISION: match the bundled ZIP reference's rescaled=true model domain [-1,1].
        x = x.clamp(0.0, 1.0).mul(2.0).sub(1.0)

        cache_path = self._cache_path(self._cache_key(x))
        if cache_path is not None and cache_path.is_file():
            output = torch.load(cache_path, map_location=self.device)
            return output.squeeze(0) if squeeze else output

        if self.diffusion_model is None:
            raise RuntimeError(
                "Diffusion checkpoint/model is required; no checkpoint was provided"
            )

        y = self.operator.A(x)
        noise_shape = x.shape
        xt = torch.randn(noise_shape, device=self.device)
        skip = self.schedule.timesteps // self.timesteps
        times = get_schedule_jump(self.timesteps, self.travel_length, self.travel_repeat)
        x0_preds = []
        for index, next_index in zip(times[:-1], times[1:]):
            timestep = index * skip
            next_timestep = next_index * skip
            at = self.schedule.abars[timestep].view(1, 1, 1, 1)
            # DECISION: the reference's t=-1 maps to abar=1 (compute_alpha prepends beta=0).
            at_next = (
                torch.ones((1, 1, 1, 1), device=self.device)
                if next_timestep < 0
                else self.schedule.abars[next_timestep].view(1, 1, 1, 1)
            )
            if next_index >= index:
                if not x0_preds:
                    raise RuntimeError("ZIP schedule requested a time jump before an x0 estimate")
                xt = at_next.sqrt() * x0_preds[-1] + (1.0 - at_next).sqrt() * torch.randn_like(xt)
                continue

            t_batch = torch.full((x.shape[0],), timestep, dtype=torch.long, device=self.device)
            predicted_noise = self.diffusion_model(xt, t_batch)
            if predicted_noise.shape[1] == 6:
                predicted_noise = predicted_noise[:, :3]
            if predicted_noise.shape != xt.shape:
                raise ValueError("Diffusion adapter output must match the noisy image shape")

            x0_t = (xt - predicted_noise * (1.0 - at).sqrt()) / at.sqrt()
            range_part = self.operator.A_pinv(y)
            x0_hat = range_part + (x0_t - self.operator.projection(x0_t))
            x0_preds.append(x0_t)

            c1 = (1.0 - at_next).sqrt() * self.eta
            c2 = (1.0 - at_next).sqrt() * torch.sqrt(
                torch.tensor(1.0 - self.eta ** 2, device=self.device)
            )
            xt = at_next.sqrt() * x0_hat + c1 * torch.randn_like(xt) + c2 * predicted_noise

        # DECISION: match reference inverse_data_transform for rescaled=true.
        output = xt.add(1.0).div(2.0).clamp(0.0, 1.0)
        if cache_path is not None:
            torch.save(output.detach().cpu(), cache_path)
        return output.squeeze(0) if squeeze else output


def train_ddpm(
    diffusion_model: nn.Module,
    dataloader: Iterable,
    schedule: ZipDiffusionSchedule,
    optimizer: torch.optim.Optimizer,
    steps: Optional[int] = None,
    recon_weight: float = 0.0,
) -> dict:
    """Train a DDPM epsilon predictor; no diffusion checkpoint is downloaded."""
    diffusion_model.train()
    schedule = schedule.to(next(diffusion_model.parameters()).device)
    losses = []
    processed_steps = 0

    for batch in dataloader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x = x.to(next(diffusion_model.parameters()).device)
        noise = torch.randn_like(x)
        timesteps = torch.randint(
            0,
            schedule.timesteps,
            (x.shape[0],),
            device=x.device,
        )
        abar = schedule.abars[timesteps].view(-1, 1, 1, 1)
        xt = abar.sqrt() * x + (1.0 - abar).sqrt() * noise
        predicted = diffusion_model(xt, timesteps)
        if predicted.shape[1] == 6:
            predicted = predicted[:, :3]

        loss = F.mse_loss(predicted, noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        processed_steps += 1
        if steps is not None and processed_steps >= steps:
            break

    if not losses:
        raise RuntimeError("No batches were available to train the diffusion model")
    return {"diffusion_loss": sum(losses) / len(losses), "steps": processed_steps}
