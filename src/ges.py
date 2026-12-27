from typing import Callable, Optional

import torch

from src.classifier import BlackBoxClassifier


class GES:
    def __init__(
        self,
        P: int = 16,
        sigma: float = 0.05,
        alpha: float = 0.5,
        k: int = 1,
        beta: float = 1.0,
        seed: Optional[int] = None,
    ):
        if P < 1:
            raise ValueError("P must be positive")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if k < 1:
            raise ValueError("k must be positive")
        self.P = P
        self.sigma = sigma
        self.alpha = alpha
        self.k = k
        self.beta = beta
        self.seed = seed
        self._generators: dict[str, torch.Generator] = {}
        self.U: Optional[torch.Tensor] = None
        self.k_eff = 0

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            generator = torch.Generator(device=device)
            if self.seed is not None:
                # Different devices have reproducible independent streams.
                generator.manual_seed(self.seed)
            self._generators[key] = generator
        return self._generators[key]

    def update_subspace(self, surrogate_gradients: torch.Tensor) -> torch.Tensor:
        """Build an orthonormal basis from available real guide gradients.

        Accepts one flattened guide, a [guides, n] matrix, or a batch of image
        gradients [guides, C, H, W]. Dependent/zero guides do not increase k_eff.
        """
        if not torch.is_tensor(surrogate_gradients) or surrogate_gradients.ndim < 1:
            raise ValueError("At least one surrogate gradient is required")
        guides = surrogate_gradients.detach()
        if guides.ndim == 1:
            guide_matrix = guides.reshape(-1, 1)
        elif guides.ndim == 2:
            guide_matrix = guides.reshape(guides.shape[0], -1).T
        else:
            guide_matrix = guides.reshape(guides.shape[0], -1).T

        if guide_matrix.shape[1] == 0 or not torch.isfinite(guide_matrix).all():
            raise ValueError("No finite surrogate guide vectors are available")

        independent = []
        for column in guide_matrix.T:
            residual = column.clone()
            for basis_column in independent:
                residual = residual - torch.dot(basis_column, residual) * basis_column
            norm = residual.norm()
            if torch.isfinite(norm) and norm > 1e-10:
                independent.append(residual / norm)
            if len(independent) == self.k:
                break
        if not independent:
            raise ValueError("No nonzero independent surrogate guide vectors are available")

        candidates = torch.stack(independent, dim=1)
        # DECISION: QR produces the orthonormal guided subspace; k_eff counts only
        # independent, real surrogate directions and is used in the covariance.
        U, _ = torch.linalg.qr(candidates, mode="reduced")
        self.U = U
        self.k_eff = U.shape[1]
        return U

    def sample(
        self,
        n: int,
        U: Optional[torch.Tensor],
        count: int = 1,
    ) -> torch.Tensor:
        if n < 1 or count < 1:
            raise ValueError("n and count must be positive")
        if U is None:
            if self.alpha < 1.0:
                raise ValueError("Guided GES requires at least one real surrogate guide")
            device = torch.device("cpu")
            dtype = torch.float32
            k_eff = 0
        else:
            U = U.detach()
            if U.ndim != 2 or U.shape[0] != n:
                raise ValueError("U must have shape [n, k_eff]")
            device = U.device
            dtype = U.dtype
            k_eff = U.shape[1]
            if k_eff == 0 and self.alpha < 1.0:
                raise ValueError("Guided GES requires at least one real surrogate guide")
            if k_eff > 0 and not torch.allclose(
                U.T @ U,
                torch.eye(k_eff, device=device, dtype=dtype),
                atol=1e-4,
                rtol=1e-4,
            ):
                raise ValueError("U must have orthonormal columns")

        generator = self._generator(device)
        z1 = torch.randn((count, n), generator=generator, dtype=dtype, device=device)
        direction = torch.sqrt(torch.tensor(self.alpha / n, dtype=dtype, device=device)) * z1
        if k_eff:
            z2 = torch.randn((count, k_eff), generator=generator, dtype=dtype, device=device)
            guided_scale = torch.sqrt(
                torch.tensor((1.0 - self.alpha) / k_eff, dtype=dtype, device=device)
            )
            direction = direction + guided_scale * (z2 @ U.T)
        samples = self.sigma * direction
        return samples[0] if count == 1 else samples

    def estimate(
        self,
        x_purified: torch.Tensor,
        targets: torch.Tensor,
        black_box: BlackBoxClassifier,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, float]:
        if x_purified.ndim < 2 or x_purified.shape[0] != targets.shape[0]:
            raise ValueError("x_purified and targets batch sizes differ or have invalid shape")
        if self.alpha < 1.0 and self.U is None:
            raise ValueError("Guided GES requires update_subspace(...) before estimate(...) when alpha < 1")

        gradients = []
        loss_sum = 0.0
        U = self.U
        for sample_index in range(x_purified.shape[0]):
            x = x_purified[sample_index : sample_index + 1]
            y = targets[sample_index : sample_index + 1]
            n = x[0].numel()
            sample_U = (
                torch.empty((n, 0), device=x.device, dtype=x.dtype)
                if U is None
                else U.to(device=x.device, dtype=x.dtype)
            )
            eps = self.sample(n, sample_U, count=self.P).reshape(
                self.P, *x.shape[1:]
            )
            expanded_x = x.detach().expand(self.P, *x.shape[1:])
            expanded_y = y.expand(self.P)
            probabilities_plus = black_box.query(
                expanded_x + eps, purpose="train_update"
            )
            probabilities_minus = black_box.query(
                expanded_x - eps, purpose="train_update"
            )
            loss_plus = loss_fn(probabilities_plus, expanded_y).reshape(-1)
            loss_minus = loss_fn(probabilities_minus, expanded_y).reshape(-1)
            if loss_plus.numel() != self.P or loss_minus.numel() != self.P:
                raise ValueError("GES loss_fn must return one loss for each perturbation i")
            differences = (loss_plus - loss_minus).reshape(
                self.P, *([1] * (x.ndim - 1))
            )
            estimate = (eps * differences).sum(dim=0, keepdim=True)
            gradients.append(self.beta / (2.0 * self.sigma**2 * self.P) * estimate)
            loss_sum += float((loss_plus.detach() + loss_minus.detach()).sum().item() * 0.5)

        g_x = torch.cat(gradients, dim=0)
        query_evaluations = x_purified.shape[0] * self.P * 2
        return g_x, loss_sum / query_evaluations
