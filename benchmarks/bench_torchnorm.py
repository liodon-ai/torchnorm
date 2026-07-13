"""Benchmark torchnorm kernels vs PyTorch native."""
import torch
import torch.nn.functional as F
import triton
from torchnorm import RMSNorm, FusedAddRMSNorm, LayerNorm

DEVICE = "cuda"
DTYPE  = torch.bfloat16
WARMUP = 50
REPS   = 200


def bench(fn, warmup=WARMUP, reps=REPS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps  # ms


print(f"\n{'='*70}")
print(f"torchnorm benchmark  |  GPU: {torch.cuda.get_device_name(0)}  |  dtype: {DTYPE}")
print(f"{'='*70}\n")

# ── RMSNorm forward ──────────────────────────────────────────────────────────
print("RMSNorm forward  (batch=16, seq_len, dim)  — lower ms = better")
print(f"{'Config':<30} {'PyTorch':>10} {'torchnorm':>10} {'speedup':>8}")
print("-" * 62)

configs = [
    (16, 512,  4096),
    (16, 1024, 4096),
    (16, 2048, 4096),
    (4,  2048, 8192),
    (1,  4096, 8192),
]

for B, S, D in configs:
    x = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE)
    w = torch.ones(D, device=DEVICE, dtype=DTYPE)

    norm_torch  = lambda: F.rms_norm(x, [D], w)
    norm_ours   = RMSNorm(D).to(DEVICE, DTYPE)
    norm_torchnorm = lambda: norm_ours(x)

    t_torch = bench(norm_torch)
    t_ours  = bench(norm_torchnorm)
    print(f"  B={B} S={S} D={D:<6} {t_torch:>10.3f} {t_ours:>10.3f} {t_torch/t_ours:>7.2f}x")

# ── RMSNorm forward+backward ─────────────────────────────────────────────────
print(f"\nRMSNorm fwd+bwd  (batch=16, seq=2048, dim)  — lower ms = better")
print(f"{'Config':<30} {'PyTorch':>10} {'torchnorm':>10} {'speedup':>8}")
print("-" * 62)

for D in [2048, 4096, 8192]:
    x_t = torch.randn(16, 2048, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
    x_o = torch.randn(16, 2048, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
    w   = torch.ones(D, device=DEVICE, dtype=DTYPE)
    norm_o = RMSNorm(D).to(DEVICE, DTYPE)

    def fwd_bwd_torch():
        out = F.rms_norm(x_t, [D], w)
        out.sum().backward()
        x_t.grad = None

    def fwd_bwd_ours():
        out = norm_o(x_o)
        out.sum().backward()
        x_o.grad = None

    t_t = bench(fwd_bwd_torch, warmup=20, reps=100)
    t_o = bench(fwd_bwd_ours,  warmup=20, reps=100)
    print(f"  B=16 S=2048 D={D:<6}       {t_t:>10.3f} {t_o:>10.3f} {t_t/t_o:>7.2f}x")

# ── FusedAddRMSNorm ──────────────────────────────────────────────────────────
print(f"\nFusedAddRMSNorm vs add+rms_norm  (batch=16, seq=2048)  — lower ms = better")
print(f"{'Config':<30} {'PyTorch':>10} {'torchnorm':>10} {'speedup':>8}")
print("-" * 62)

for D in [2048, 4096, 8192]:
    x   = torch.randn(16, 2048, D, device=DEVICE, dtype=DTYPE)
    res = torch.randn(16, 2048, D, device=DEVICE, dtype=DTYPE)
    w   = torch.ones(D, device=DEVICE, dtype=DTYPE)
    fused = FusedAddRMSNorm(D).to(DEVICE, DTYPE)

    def unfused():
        r2  = x + res
        return F.rms_norm(r2, [D], w)

    def fused_fn():
        return fused(x, res)

    t_u = bench(unfused)
    t_f = bench(fused_fn)
    print(f"  B=16 S=2048 D={D:<6}       {t_u:>10.3f} {t_f:>10.3f} {t_u/t_f:>7.2f}x")

# ── Correctness check ────────────────────────────────────────────────────────
print(f"\nCorrectness (bfloat16, atol=0.02):")
for D in [2048, 4096]:
    x = torch.randn(8, 512, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
    w = torch.ones(D, device=DEVICE, dtype=DTYPE)
    norm_o = RMSNorm(D).to(DEVICE, DTYPE)
    norm_o.weight.data.copy_(w)

    out_ref = F.rms_norm(x, [D], w)
    out_our = norm_o(x)
    match = torch.allclose(out_ref, out_our, atol=0.02)
    max_err = (out_ref - out_our).abs().max().item()
    print(f"  D={D}: fwd match={match}  max_err={max_err:.5f}")

    out_ref.sum().backward(); dx_ref = x.grad.clone(); x.grad = None
    out_our.sum().backward(); dx_our = x.grad.clone(); x.grad = None
    bwd_match = torch.allclose(dx_ref, dx_our, atol=0.02)
    bwd_err = (dx_ref - dx_our).abs().max().item()
    print(f"  D={D}: bwd match={bwd_match}  max_err={bwd_err:.5f}")
