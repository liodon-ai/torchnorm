from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._triton import _TRITON, fused_rms_norm, fused_add_rms_norm


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalisation (Zhang & Sennrich, 2019).

    Drop-in replacement for ``nn.RMSNorm`` with a fused Triton kernel that
    reads each element once, computes the RMS and applies the weight in a
    single pass — roughly 2× faster than the PyTorch eager path at typical
    LLM hidden dimensions.

    Args:
        dim: Last dimension of the input tensor (the one being normalised).
        eps: Numerical stability constant.  Default ``1e-6``.
        elementwise_affine: If ``True`` (default), learnable per-element scale.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is None:
            w = torch.ones(self.dim, dtype=x.dtype, device=x.device)
        else:
            w = self.weight

        if _TRITON and x.is_cuda:
            return fused_rms_norm(x, w.to(x.dtype), self.eps)

        # PyTorch fallback: compute in float32, cast back
        return F.rms_norm(x, (self.dim,), w.to(x.dtype), self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class FusedAddRMSNorm(nn.Module):
    """Pre-norm transformer block primitive: ``out, residual = rms_norm(x + residual), x + residual``.

    Fuses the residual add and the RMS normalisation into one kernel so the
    combined tensor is read and written only once.  The updated residual is
    returned alongside the normalised output so callers can use it in the next
    block without re-adding.

    This pattern appears in every LLaMA / Mistral / Gemma / Qwen layer::

        hidden, residual = fused_add_rms_norm(hidden, residual, weight, eps)
        # ... attention or FFN on hidden ...

    Args:
        dim: Hidden dimension.
        eps: Numerical stability constant.  Default ``1e-6``.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim    = dim
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _TRITON and x.is_cuda:
            return fused_add_rms_norm(x, residual, self.weight.to(x.dtype), self.eps)

        # Fallback: explicit residual add then RMSNorm
        h = x + residual
        out = F.rms_norm(h, (self.dim,), self.weight.to(x.dtype), self.eps)
        return out, h

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"
