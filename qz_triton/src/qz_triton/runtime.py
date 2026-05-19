"""Runtime detection for optional Triton dependencies."""

from __future__ import annotations


class TritonUnavailableError(RuntimeError):
    """Raised when a Triton kernel is requested without a usable GPU runtime."""


def triton_available() -> bool:
    """Return whether JAX-Triton and a CUDA-capable JAX runtime are importable."""
    try:
        import jax
        import jax_triton  # noqa: F401
        import triton  # noqa: F401
    except Exception:
        return False
    try:
        return any(device.platform == "gpu" for device in jax.devices())
    except Exception:
        return False


def require_triton():
    """Import JAX-Triton dependencies or raise a clear package-level error."""
    try:
        import jax
        import jax.numpy as jnp
        import jax_triton as jt
        import triton
        import triton.language as tl
    except Exception as exc:  # pragma: no cover - environment dependent
        raise TritonUnavailableError(
            "qz-triton GPU kernels require jax, jax-triton, and triton to be installed"
        ) from exc
    if not any(device.platform == "gpu" for device in jax.devices()):  # pragma: no cover
        raise TritonUnavailableError("qz-triton GPU kernels require a JAX CUDA device")
    jax.config.update("jax_enable_x64", True)
    return jax, jnp, jt, triton, tl
