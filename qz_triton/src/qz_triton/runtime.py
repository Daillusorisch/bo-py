"""Runtime detection for optional Triton dependencies."""

from __future__ import annotations


class TritonUnavailableError(RuntimeError):
    """Raised when a Triton kernel is requested without a usable GPU runtime."""


def triton_available() -> bool:
    """Return whether Triton and a CUDA-capable torch runtime are importable."""
    try:
        import torch
        import triton  # noqa: F401
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def require_triton():
    """Import optional GPU dependencies or raise a clear package-level error."""
    try:
        import torch
        import triton
        import triton.language as tl
    except Exception as exc:  # pragma: no cover - environment dependent
        raise TritonUnavailableError(
            "qz-triton GPU kernels require the optional 'gpu' dependencies: "
            "torch and triton"
        ) from exc
    if not torch.cuda.is_available():  # pragma: no cover - environment dependent
        raise TritonUnavailableError("qz-triton GPU kernels require a CUDA device")
    return torch, triton, tl
