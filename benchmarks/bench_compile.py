"""Benchmark torchnorm vs vanilla PyTorch vs torch.compile."""
import torch
import torch.nn.functional as F
import sys, json

sys.path.insert(0, "/home/pyadla/Desktop/torchnorm")
from torchnorm import RMSNorm, FusedAddRMSNorm

DEVICE = "cuda"
DTYPE  = torch.bfloat16
WARMUP = 60
REPS   = 300
B, S   = 16, 1024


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
    return start.elapsed_time(end) / reps


results = {}

# ── RMSNorm fwd+bwd by hidden dim ────────────────────────────────────────────
print("RMSNorm fwd+bwd — vanilla vs compiled vs torchnorm")
print(f"{'D':<6} {'vanilla':>10} {'compiled':>10} {'torchnorm':>10}")

dims = [512, 1024, 2048, 4096, 8192]
r_vanilla, r_compiled, r_ours = [], [], []

for D in dims:
    x_v = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
    x_c = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
    x_o = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE, requires_grad=True)
    w   = torch.ones(D, device=DEVICE, dtype=DTYPE)
    norm_o = RMSNorm(D).to(DEVICE, DTYPE)

    def fwd_bwd_v():
        F.rms_norm(x_v, [D], w).sum().backward()
        x_v.grad = None

    def _compiled_inner(x):
        return F.rms_norm(x, [D], w)
    compiled_fn = torch.compile(_compiled_inner, fullgraph=True)

    def fwd_bwd_c():
        compiled_fn(x_c).sum().backward()
        x_c.grad = None

    def fwd_bwd_o():
        norm_o(x_o).sum().backward()
        x_o.grad = None

    # compile warmup (separate, don't count)
    for _ in range(5):
        fwd_bwd_c()

    tv = bench(fwd_bwd_v, warmup=20, reps=150)
    tc = bench(fwd_bwd_c, warmup=20, reps=150)
    to = bench(fwd_bwd_o, warmup=20, reps=150)
    r_vanilla.append(tv)
    r_compiled.append(tc)
    r_ours.append(to)
    print(f"  D={D:<5} {tv:>10.3f} {tc:>10.3f} {to:>10.3f}")

results["rms_fwdbwd"] = {
    "dims": dims,
    "vanilla":   r_vanilla,
    "compiled":  r_compiled,
    "torchnorm": r_ours,
}

# ── FusedAddRMSNorm by dim ────────────────────────────────────────────────────
print("\nFusedAddRMSNorm — vanilla vs compiled vs torchnorm")
print(f"{'D':<6} {'vanilla':>10} {'compiled':>10} {'torchnorm':>10}")

f_vanilla, f_compiled, f_ours = [], [], []

for D in dims:
    x   = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE)
    res = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE)
    w   = torch.ones(D, device=DEVICE, dtype=DTYPE)
    fused = FusedAddRMSNorm(D).to(DEVICE, DTYPE)

    def unfused():
        return F.rms_norm(x + res, [D], w)

    def _unfused_inner(a, b):
        return F.rms_norm(a + b, [D], w)
    compiled_unfused = torch.compile(_unfused_inner, fullgraph=True)

    def compiled_fn():
        return compiled_unfused(x, res)

    def fused_fn():
        return fused(x, res)

    for _ in range(5):
        compiled_fn()

    tv = bench(unfused)
    tc = bench(compiled_fn, warmup=20, reps=150)
    to = bench(fused_fn)
    f_vanilla.append(tv)
    f_compiled.append(tc)
    f_ours.append(to)
    print(f"  D={D:<5} {tv:>10.3f} {tc:>10.3f} {to:>10.3f}")

results["fused_add"] = {
    "dims": dims,
    "vanilla":   f_vanilla,
    "compiled":  f_compiled,
    "torchnorm": f_ours,
}

# ── RMSNorm fwd by hidden dim ─────────────────────────────────────────────────
print("\nRMSNorm forward only — vanilla vs compiled vs torchnorm")
print(f"{'D':<6} {'vanilla':>10} {'compiled':>10} {'torchnorm':>10}")

fwd_v, fwd_c, fwd_o = [], [], []

for D in dims:
    x   = torch.randn(B, S, D, device=DEVICE, dtype=DTYPE)
    w   = torch.ones(D, device=DEVICE, dtype=DTYPE)
    norm_o = RMSNorm(D).to(DEVICE, DTYPE)

    def fn_v():
        return F.rms_norm(x, [D], w)

    def _inner(a):
        return F.rms_norm(a, [D], w)
    compiled_fwd = torch.compile(_inner, fullgraph=True)

    def fn_c():
        return compiled_fwd(x)

    def fn_o():
        return norm_o(x)

    for _ in range(5):
        fn_c()

    tv = bench(fn_v)
    tc = bench(fn_c, warmup=20, reps=150)
    to = bench(fn_o)
    fwd_v.append(tv)
    fwd_c.append(tc)
    fwd_o.append(to)
    print(f"  D={D:<5} {tv:>10.3f} {tc:>10.3f} {to:>10.3f}")

results["rms_fwd"] = {
    "dims": dims,
    "vanilla":   fwd_v,
    "compiled":  fwd_c,
    "torchnorm": fwd_o,
}

print("\n\nJSON:")
print(json.dumps(results, indent=2))
