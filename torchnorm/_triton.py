try:
    import triton
    import triton.language as tl
    _TRITON = True
except ImportError:
    triton = None
    _TRITON = False

import torch

# ── helpers ───────────────────────────────────────────────────────────────────

def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _block(D: int) -> int:
    b = _next_pow2(D)
    if b > 65536:
        raise ValueError(f"hidden dim {D} exceeds fused-kernel maximum (65536)")
    return b


# ── RMSNorm kernels ───────────────────────────────────────────────────────────

if _TRITON:
    @triton.jit
    def _rms_norm_fwd_kernel(
        X, W, Y,
        stride,
        D, eps,
        BLOCK: tl.constexpr,
    ):
        row  = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D

        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        rms_inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        x_hat = x * rms_inv
        w = tl.load(W + cols, mask=mask, other=1.0)
        tl.store(Y + row * stride + cols, x_hat * w, mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        DY, X, W,
        DX, DW,
        stride,
        D, eps,
        BLOCK: tl.constexpr,
    ):
        row  = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D

        x  = tl.load(X  + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w  = tl.load(W  + cols, mask=mask, other=1.0).to(tl.float32)

        rms_inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        x_hat   = x * rms_inv
        wdy     = w * dy
        c       = tl.sum(wdy * x_hat, 0) / D
        dx      = rms_inv * (wdy - x_hat * c)
        tl.store(DX + row * stride + cols, dx, mask=mask)
        tl.atomic_add(DW + cols, dy * x_hat, mask=mask)

    class _RMSNormFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, eps):
            shape = x.shape
            D     = shape[-1]
            x2d   = x.contiguous().view(-1, D)
            N     = x2d.shape[0]
            BLOCK = _block(D)
            out   = torch.empty_like(x2d)
            _rms_norm_fwd_kernel[(N,)](x2d, weight, out, x2d.stride(0), D, eps, BLOCK=BLOCK)
            ctx.save_for_backward(x2d, weight)
            ctx.eps   = eps
            ctx.BLOCK = BLOCK
            return out.view(shape)

        @staticmethod
        def backward(ctx, dy):
            x2d, weight = ctx.saved_tensors
            N, D  = x2d.shape
            dy2d  = dy.contiguous().view(N, D)
            dx    = torch.empty_like(x2d)
            dw    = torch.zeros(D, dtype=torch.float32, device=x2d.device)
            _rms_norm_bwd_kernel[(N,)](
                dy2d, x2d, weight, dx, dw,
                x2d.stride(0), D, ctx.eps, BLOCK=ctx.BLOCK,
            )
            return dx.view_as(dy), dw.to(weight.dtype), None

    def fused_rms_norm(x: "torch.Tensor", weight: "torch.Tensor", eps: float) -> "torch.Tensor":
        return _RMSNormFunc.apply(x, weight, eps)


# ── FusedAddRMSNorm kernels ───────────────────────────────────────────────────
# Fuses residual-add + RMSNorm into one kernel: out = rms_norm(x + residual)
# Optionally writes the updated residual (x + residual) back in-place.

if _TRITON:
    @triton.jit
    def _fused_add_rms_norm_fwd_kernel(
        X, R, W, Y, R_OUT,
        stride,
        D, eps,
        BLOCK: tl.constexpr,
    ):
        row  = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D

        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(R_OUT + row * stride + cols, h.to(tl.bfloat16), mask=mask)

        rms_inv = tl.rsqrt(tl.sum(h * h, 0) / D + eps)
        x_hat   = h * rms_inv
        w = tl.load(W + cols, mask=mask, other=1.0)
        tl.store(Y + row * stride + cols, x_hat * w, mask=mask)

    @triton.jit
    def _fused_add_rms_norm_bwd_kernel(
        DY, X_PLUS_R, W,
        DX, DR, DW,
        stride,
        D, eps,
        BLOCK: tl.constexpr,
    ):
        row  = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D

        # X_PLUS_R holds (x + residual) saved from forward
        h   = tl.load(X_PLUS_R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        dy  = tl.load(DY       + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w   = tl.load(W        + cols,          mask=mask, other=1.0).to(tl.float32)

        rms_inv = tl.rsqrt(tl.sum(h * h, 0) / D + eps)
        x_hat   = h * rms_inv
        wdy     = w * dy
        c       = tl.sum(wdy * x_hat, 0) / D
        dh      = rms_inv * (wdy - x_hat * c)

        # gradient flows to both x and residual identically
        tl.store(DX + row * stride + cols, dh, mask=mask)
        tl.store(DR + row * stride + cols, dh, mask=mask)
        tl.atomic_add(DW + cols, dy * x_hat, mask=mask)

    class _FusedAddRMSNormFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, residual, weight, eps):
            shape = x.shape
            D     = shape[-1]
            x2d   = x.contiguous().view(-1, D)
            r2d   = residual.contiguous().view(-1, D)
            N     = x2d.shape[0]
            BLOCK = _block(D)
            out   = torch.empty_like(x2d)
            r_out = torch.empty_like(r2d)  # updated residual written by kernel, no pre-clone needed
            _fused_add_rms_norm_fwd_kernel[(N,)](
                x2d, r2d, weight, out, r_out, x2d.stride(0), D, eps, BLOCK=BLOCK,
            )
            ctx.save_for_backward(r_out, weight)
            ctx.eps   = eps
            ctx.BLOCK = BLOCK
            return out.view(shape), r_out.view(shape)

        @staticmethod
        def backward(ctx, dy, dr_pass):
            h2d, weight = ctx.saved_tensors
            N, D  = h2d.shape
            dy2d  = dy.contiguous().view(N, D)
            dx    = torch.empty_like(h2d)
            dr    = torch.empty_like(h2d)
            dw    = torch.zeros(D, dtype=torch.float32, device=h2d.device)
            _fused_add_rms_norm_bwd_kernel[(N,)](
                dy2d, h2d, weight, dx, dr, dw,
                h2d.stride(0), D, ctx.eps, BLOCK=ctx.BLOCK,
            )
            return dx.view_as(dy), dr.view_as(dy), dw.to(weight.dtype), None

    def fused_add_rms_norm(
        x: "torch.Tensor",
        residual: "torch.Tensor",
        weight: "torch.Tensor",
        eps: float,
    ):
        return _FusedAddRMSNormFunc.apply(x, residual, weight, eps)


# ── LayerNorm kernels ─────────────────────────────────────────────────────────

if _TRITON:
    @triton.jit
    def _layer_norm_fwd_kernel(
        X, W, B, Y, Mean, Rstd,
        stride,
        D, eps,
        HAS_BIAS: tl.constexpr,
        BLOCK:    tl.constexpr,
    ):
        row  = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D

        x    = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, 0) / D
        xc   = tl.where(mask, x - mean, 0.0)
        var  = tl.sum(xc * xc, 0) / D
        rstd = tl.rsqrt(var + eps)
        x_hat = xc * rstd

        w   = tl.load(W + cols, mask=mask, other=1.0)
        out = x_hat * w
        if HAS_BIAS:
            b   = tl.load(B + cols, mask=mask, other=0.0)
            out = out + b

        tl.store(Y    + row * stride + cols, out,  mask=mask)
        tl.store(Mean + row,                 mean)
        tl.store(Rstd + row,                 rstd)

    @triton.jit
    def _layer_norm_bwd_kernel(
        DY, X, W, Mean, Rstd,
        DX, DW, DB,
        stride,
        D,
        HAS_BIAS: tl.constexpr,
        BLOCK:    tl.constexpr,
    ):
        row  = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D

        x    = tl.load(X    + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        dy   = tl.load(DY   + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w    = tl.load(W    + cols,          mask=mask, other=1.0).to(tl.float32)
        mean = tl.load(Mean + row).to(tl.float32)
        rstd = tl.load(Rstd + row).to(tl.float32)

        x_hat = (x - mean) * rstd
        wdy   = w * dy
        c1    = tl.sum(wdy, 0) / D
        c2    = tl.sum(wdy * x_hat, 0) / D
        dx    = rstd * (wdy - c1 - x_hat * c2)
        tl.store(DX + row * stride + cols, dx, mask=mask)

        tl.atomic_add(DW + cols, dy * x_hat, mask=mask)
        if HAS_BIAS:
            tl.atomic_add(DB + cols, dy, mask=mask)

    class _LayerNormFunc(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, eps):
            shape    = x.shape
            D        = shape[-1]
            x2d      = x.contiguous().view(-1, D)
            N        = x2d.shape[0]
            BLOCK    = _block(D)
            has_bias = bias is not None
            out  = torch.empty_like(x2d)
            mean = torch.empty(N, dtype=torch.float32, device=x.device)
            rstd = torch.empty(N, dtype=torch.float32, device=x.device)
            _layer_norm_fwd_kernel[(N,)](
                x2d, weight, bias if has_bias else weight,  # dummy for B when no bias
                out, mean, rstd,
                x2d.stride(0), D, eps,
                HAS_BIAS=has_bias, BLOCK=BLOCK,
            )
            ctx.save_for_backward(x2d, weight, mean, rstd)
            ctx.has_bias = has_bias
            ctx.eps      = eps
            ctx.BLOCK    = BLOCK
            return out.view(shape)

        @staticmethod
        def backward(ctx, dy):
            x2d, weight, mean, rstd = ctx.saved_tensors
            N, D     = x2d.shape
            has_bias = ctx.has_bias
            dy2d = dy.contiguous().view(N, D)
            dx   = torch.empty_like(x2d)
            dw   = torch.zeros(D, dtype=torch.float32, device=x2d.device)
            db   = torch.zeros(D, dtype=torch.float32, device=x2d.device) if has_bias else None
            _layer_norm_bwd_kernel[(N,)](
                dy2d, x2d, weight, mean, rstd,
                dx, dw, db if has_bias else dw,  # dummy for DB when no bias
                x2d.stride(0), D,
                HAS_BIAS=has_bias, BLOCK=ctx.BLOCK,
            )
            db_out = db.to(weight.dtype) if has_bias else None
            return dx.view_as(dy), dw.to(weight.dtype), db_out, None

    def fused_layer_norm(
        x: "torch.Tensor",
        weight: "torch.Tensor",
        bias: "torch.Tensor | None",
        eps: float,
    ) -> "torch.Tensor":
        return _LayerNormFunc.apply(x, weight, bias, eps)
