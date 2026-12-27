from pathlib import Path

import torch
from torch import nn

from archs.dncnn import DnCNN


class Denoiser(nn.Module):
    """Residual DnCNN wrapped for ZIP -> denoiser -> classifier use."""

    def __init__(
        self,
        image_channels: int = 3,
        depth: int = 17,
        n_channels: int = 64,
    ):
        super().__init__()
        self.backbone = DnCNN(
            depth=depth,
            n_channels=n_channels,
            image_channels=image_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).clamp(0.0, 1.0)

    def load_checkpoint(self, checkpoint: str) -> None:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Denoiser checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu")
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state_dict, dict):
            raise TypeError("Denoiser checkpoint must contain a state_dict")
        try:
            self.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            normalized = {key.removeprefix("module."): value for key, value in state_dict.items()}
            self.load_state_dict(normalized, strict=True)
