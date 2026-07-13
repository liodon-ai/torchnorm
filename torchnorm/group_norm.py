import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupNorm(nn.Module):
    """Group Normalisation (Wu & He, 2018).

    Each group of ``num_channels // num_groups`` channels is normalised
    independently.  Canonical use: diffusion UNets, CNNs where batch
    statistics are unstable.

    Interface matches ``torch.nn.GroupNorm``.  A fused Triton kernel is
    planned; the current implementation delegates to ``F.group_norm``.

    Args:
        num_groups:   Number of groups to divide channels into.
        num_channels: Total number of channels.
        eps:          Numerical stability constant.  Default ``1e-5``.
        affine:       Learnable per-channel weight and bias.  Default ``True``.
    """

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
    ) -> None:
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        self.num_groups   = num_groups
        self.num_channels = num_channels
        self.eps          = eps
        self.affine       = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias   = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias",   None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)

    def extra_repr(self) -> str:
        return f"num_groups={self.num_groups}, num_channels={self.num_channels}, eps={self.eps}, affine={self.affine}"


class InstanceNorm(nn.Module):
    """Instance Normalisation (Ulyanov et al., 2016).

    Normalises each (sample, channel) pair independently over spatial
    dimensions.  Standard in style transfer and image generation.

    Args:
        num_features:  Number of channels C in the ``(N, C, *)`` input.
        eps:           Numerical stability constant.  Default ``1e-5``.
        affine:        Learnable per-channel scale and bias.  Default ``False``
                       (matches PyTorch default).
        track_running_stats: Not used; included for API compatibility.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps          = eps
        self.affine       = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias   = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias",   None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.instance_norm expects (N, C, *); support (N, C) by unsqueezing
        if x.dim() == 2:
            x = x.unsqueeze(-1)
            return F.instance_norm(x, weight=self.weight, bias=self.bias, eps=self.eps).squeeze(-1)
        return F.instance_norm(x, weight=self.weight, bias=self.bias, eps=self.eps)

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, eps={self.eps}, affine={self.affine}"


class ScaleNorm(nn.Module):
    """ScaleNorm (Nguyen & Salazar, 2019): normalise by L2 norm, scale by g.

    Simpler than LayerNorm — no mean subtraction, single learnable scalar.
    Used in some seq2seq models as a cheaper alternative::

        out = x / (||x||_2 / sqrt(D)) * g  =  x / rms(x) * g

    which is RMSNorm with a tied (shared) scalar weight.

    Args:
        dim:   Last dimension of the input (used to initialise ``g``).
        eps:   Numerical stability constant.  Default ``1e-5``.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim   = dim
        self.eps   = eps
        self.scale = nn.Parameter(torch.tensor(float(dim) ** 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().norm(dim=-1, keepdim=True).clamp(min=self.eps)
        return (x.float() / norm * self.scale).to(x.dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"
