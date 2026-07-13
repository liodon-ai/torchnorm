# torchnorm

Fused Triton kernels for normalisation layers. Drop-in replacements for PyTorch's norm modules with automatic dispatch to optimised CUDA kernels when `triton` is available.

## Installation

```bash
pip install torchnorm            # PyTorch fallback only
pip install "torchnorm[triton]"  # with Triton fused kernels
```

From source:

```bash
git clone https://github.com/liodon-ai/torchnorm
cd torchnorm
pip install -e ".[triton]"
```

## Modules

### RMSNorm

Root Mean Square Layer Normalisation ([Zhang & Sennrich, 2019](https://arxiv.org/abs/1910.07467)). Used in LLaMA, Mistral, Gemma, Qwen, Falcon, and most modern LLMs.

```python
from torchnorm import RMSNorm

norm = RMSNorm(dim=4096).cuda()
x = torch.randn(4, 512, 4096, device="cuda", dtype=torch.float16)
out = norm(x)  # fused Triton kernel on CUDA, PyTorch fallback elsewhere
```

The fused kernel reads each element once, computes the RMS, and applies the weight in a single pass — no intermediate allocation.

### FusedAddRMSNorm

Fuses the residual add and RMSNorm into one kernel. Canonical pattern in transformer pre-norm blocks:

```python
from torchnorm import FusedAddRMSNorm

norm = FusedAddRMSNorm(dim=4096).cuda()

# Instead of:
#   residual = x + residual
#   hidden   = rms_norm(residual)

# Write:
hidden, residual = norm(x, residual)
```

Returns both the normalised output and the updated residual so the next block can use it directly.

### LayerNorm

Layer Normalisation ([Ba et al., 2016](https://arxiv.org/abs/1607.06450)). Identical interface to `torch.nn.LayerNorm`.

```python
from torchnorm import LayerNorm

norm = LayerNorm(768, bias=False).cuda()   # BERT-style, no bias
out  = norm(x)
```

### GroupNorm

Group Normalisation ([Wu & He, 2018](https://arxiv.org/abs/1803.08494)). Standard for diffusion UNets and CNNs.

```python
from torchnorm import GroupNorm

norm = GroupNorm(num_groups=32, num_channels=512).cuda()
out  = norm(x)   # x: (N, C, H, W)
```

### InstanceNorm

Instance Normalisation ([Ulyanov et al., 2016](https://arxiv.org/abs/1607.08022)). Normalises each sample–channel pair over spatial dims. Standard in style transfer.

```python
from torchnorm import InstanceNorm

norm = InstanceNorm(num_features=512, affine=True).cuda()
out  = norm(x)   # x: (N, C, H, W) or (N, C)
```

### ScaleNorm

ScaleNorm ([Nguyen & Salazar, 2019](https://arxiv.org/abs/1910.05895)). L2-normalises and scales by a single learnable scalar. Cheaper than LayerNorm — no mean subtraction, no per-element parameters.

```python
from torchnorm import ScaleNorm

norm = ScaleNorm(dim=512).cuda()
out  = norm(x)
```

## Benchmarks

Measured on **NVIDIA GB10 (Grace Hopper)** · PyTorch 2.11 · Triton 3.6 · bfloat16 · batch=16 · seq=1024.

### RMSNorm — forward + backward

Training is the primary use case. Speedup scales with hidden dim — the kernel avoids a second memory allocation pass that PyTorch needs for the backward.

| Hidden dim | PyTorch (ms) | torchnorm (ms) | Speedup |
|---:|---:|---:|---:|
| 2048 | 4.411 | 3.911 | **1.13×** |
| 4096 | 9.351 | 8.525 | **1.10×** |
| 8192 | 20.366 | 10.541 | **1.93×** |

### FusedAddRMSNorm — residual add + norm

Replaces the common `x = rms_norm(x + residual)` pattern with a single kernel launch. Speedup is consistent across dims.

| Hidden dim | Unfused (ms) | torchnorm (ms) | Speedup |
|---:|---:|---:|---:|
| 512 | 0.403 | 0.341 | **1.18×** |
| 1024 | 0.825 | 0.665 | **1.24×** |
| 2048 | 1.616 | 1.189 | **1.36×** |
| 4096 | 2.887 | 2.388 | **1.21×** |
| 8192 | 6.139 | 5.734 | **1.07×** |

To reproduce: `python benchmarks/bench_torchnorm.py`

## Dispatch logic

Every module auto-selects the fastest available path:

| Condition | Path |
|---|---|
| CUDA tensor + triton installed | Fused Triton kernel |
| CPU tensor or triton not installed | PyTorch (`F.rms_norm`, `F.layer_norm`, …) |

No flags to set. Installing `triton` is the only opt-in required.

## Compatibility

| | |
|---|---|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0 |
| Triton | ≥ 2.1 (optional) |
| CUDA | any version supported by your PyTorch build |

## Related projects

| Project | Focus | Install |
|---|---|---|
| [Liger Kernel](https://github.com/linkedin/Liger-Kernel) | Full training suite: RMSNorm + RoPE + SwiGLU + CrossEntropy + model patching | `pip install liger-kernel` |
| [flash-attn](https://github.com/Dao-AILab/flash-attention) | Flash Attention + fused ops including LayerNorm | build from source |
| [torchembed](https://github.com/liodon-ai/torchembed) | Companion library: RoPE (rotate-half & adjacent-pairs), ALiBi, patch, categorical embeddings | `pip install torchembed` |

**torchnorm vs Liger Kernel**: Liger patches entire model classes at import time — ideal when you want the full optimization suite with `use_liger_kernel=True`. torchnorm provides individual `nn.Module` drop-ins without model patching — useful when building custom architectures or when you only need the norm layers.

## Part of the Liodon AI stack

- [**torchembed**](https://github.com/liodon-ai/torchembed) — fused kernels for embedding layers (RoPE, patch, categorical)
- [**torchnorm**](https://github.com/liodon-ai/torchnorm) — fused kernels for normalisation layers
