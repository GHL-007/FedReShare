"""Gaussian-kernel MMD used by Eq. (5) of the FedReShare paper."""

from typing import Optional

import torch


def _as_matrix(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2:
        raise ValueError(f"MMD expects a 2-D tensor, got shape {tuple(x.shape)}")
    return x


def _resolve_sigma(x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma > 0:
        return torch.as_tensor(sigma, device=x.device, dtype=x.dtype)

    # A non-positive value explicitly requests the median heuristic.
    joined = torch.cat([x, y], dim=0)
    if joined.size(0) <= 1:
        return torch.ones((), device=x.device, dtype=x.dtype)
    distances = torch.pdist(joined, p=2)
    positive = distances[distances > 0]
    if positive.numel() == 0:
        return torch.ones((), device=x.device, dtype=x.dtype)
    return positive.median().clamp_min(1e-8)


def gaussian_kernel(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    x = _as_matrix(x)
    y = _as_matrix(y).to(x.device, dtype=x.dtype)
    bandwidth = _resolve_sigma(x, y, float(sigma))
    squared_distance = torch.cdist(x, y, p=2).pow(2)
    return torch.exp(-squared_distance / (2.0 * bandwidth.pow(2)))


def gaussian_mmd2(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Biased empirical MMD^2, exactly the squared RKHS mean distance in Eq. (5)."""

    x = _as_matrix(x)
    y = _as_matrix(y).to(x.device, dtype=x.dtype)
    if x.size(0) == 0 or y.size(0) == 0:
        return torch.zeros((), device=x.device, dtype=x.dtype)

    value = (
        gaussian_kernel(x, x, sigma).mean()
        + gaussian_kernel(y, y, sigma).mean()
        - 2.0 * gaussian_kernel(x, y, sigma).mean()
    )
    return value.clamp_min(0.0)


def mmd_consistency(
    representatives: torch.Tensor,
    cross_view_prototypes: Optional[torch.Tensor],
    sigma: float,
    temperature: float,
) -> Optional[torch.Tensor]:
    """Return exp(-MMD^2/tau_mmd), or None when no historical prototypes exist."""

    if cross_view_prototypes is None or cross_view_prototypes.numel() == 0:
        return None
    distance = gaussian_mmd2(representatives, cross_view_prototypes, sigma=sigma)
    return torch.exp(-distance / max(float(temperature), 1e-8))
