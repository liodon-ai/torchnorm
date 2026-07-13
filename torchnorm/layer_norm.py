from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._triton import _TRITON, fused_layer_norm


class LayerNorm(nn.Module):
    """Layer Normalisation (Ba et al., 2016) with a fused Triton kernel.

    Identical interface to ``torch.nn.LayerNorm`` (single normalised shape
    supported).  The fused kernel computes mean, variance, and affine transform
    in one pass over the data.

    Args:
        normalized_shape: Size of the last dimension (int) or a 1-element tuple.
        eps: Numerical stability constant.  Default ``1e-5``.
        elementwise_affine: Learnable weight and bias when ``True`` (default).
        bias: Include bias term.  Ignored when ``elementwise_affine=False``.
            Default ``True``.
    """

    def __init__(
        self,
        normalized_shape: int | tuple[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        if len(normalized_shape) != 1:
            raise ValueError("torchnorm.LayerNorm only supports 1-D normalized_shape")
        self.normalized_shape = tuple(normalized_shape)
        self.dim = normalized_shape[0]
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.dim))
            self.bias   = nn.Parameter(torch.zeros(self.dim)) if bias else None
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias",   None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is None:
            return F.layer_norm(x, self.normalized_shape, None, None, self.eps)

        w = self.weight.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None

        if _TRITON and x.is_cuda:
            return fused_layer_norm(x, w, b, self.eps)

        return F.layer_norm(x, self.normalized_shape, w, b, self.eps)

    def extra_repr(self) -> str:
        return (
            f"normalized_shape={self.normalized_shape}, eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine}"
        )
