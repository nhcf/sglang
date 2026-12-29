from __future__ import annotations

import json
import logging
import os
from collections import defaultdict

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import alloc_mmap
from sglang.srt.runtime_context import get_memory

logger = logging.getLogger(__name__)

_CUDA_HOST_REGISTERED_RANGES_ATTR = "_sglang_cuda_host_registered_ranges"


class HostTensorAllocator:
    def __init__(self):
        """Initialize the HostTensorAllocator."""
        self.dtype = None
        self.dims = None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert (
            device == "cpu"
        ), f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
        self.dtype = dtype
        self.dims = dims
        return alloc_mmap(dims, dtype)


class ShmHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @property
    def mm(self):
        return self.mms[0] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert (
            device == "cpu"
        ), f"ShmHostTensorAllocator only supports CPU allocations; got device={device!r}"
        self.dtype = dtype
        self.dims = dims
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        tensor, fd, mm = alloc_shm(dims, dtype)
        self.fds.append(fd)
        self.mms.append(mm)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fds = []


def get_allocator_from_storage(allocator_type):
    if allocator_type == "mooncake":
        try:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeHostTensorAllocator,
            )

            return MooncakeHostTensorAllocator()
        except ImportError:
            logger.warning(
                "Mooncake's tensor allocator requires mooncake >= 0.3.8.post1. "
                "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'. "
                "Fallback to use default allocator."
            )
            return HostTensorAllocator()
    elif allocator_type == "mori":
        try:
            from sglang.srt.mem_cache.storage.umbp.umbp_host_allocator import (
                UMBPHostTensorAllocator,
            )

            return UMBPHostTensorAllocator()
        except (ImportError, RuntimeError) as exc:
            logger.warning(
                "UMBPHostTensorAllocator unavailable (%s). "
                "Falling back to torch.empty-based allocator.",
                exc,
            )
            return HostTensorAllocator()
    elif allocator_type == "shm":
        return ShmHostTensorAllocator()
    else:
        return HostTensorAllocator()


def get_allocator_type() -> str:
    """The host-allocator kind the published HiCache configuration asks for."""

    backend = get_memory().hicache_storage_backend
    if backend == "shm":
        return "shm"
    if backend == "dynamic":
        extra_config_str = get_memory().hicache_storage_backend_extra_config
        if extra_config_str:
            try:
                config = json.loads(extra_config_str)
                if config.get("allocator") == "shm":
                    return "shm"
            except Exception:
                pass
    return backend or "default"


def _nhinfer_clear_registration_error(cudart, expected: int) -> None:
    """Consume only the error from the immediately preceding registration."""
    get_error = getattr(cudart, "cudaGetLastError", None)
    if get_error is None:
        # Resolve through the already-loaded torch extension's dependency scope.
        # Multiple CUDA runtimes may coexist (torch wheel and toolkit/plugins).
        # Do not choose by path order or clear every runtime's error slot.
        import ctypes

        runtime = ctypes.CDLL(
            torch._C.__file__, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL
        )

        class DlInfo(ctypes.Structure):
            _fields_ = [
                ("filename", ctypes.c_char_p),
                ("base", ctypes.c_void_p),
                ("symbol", ctypes.c_char_p),
                ("address", ctypes.c_void_p),
            ]

        dladdr = ctypes.CDLL(None).dladdr
        dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
        dladdr.restype = ctypes.c_int
        owners = []
        for name in ("cudaHostRegister", "cudaHostUnregister", "cudaGetLastError"):
            symbol = getattr(runtime, name)
            info = DlInfo()
            if not dladdr(ctypes.cast(symbol, ctypes.c_void_p), ctypes.byref(info)):
                raise RuntimeError(f"Cannot resolve torch CUDA symbol owner: {name}")
            if not info.base or not info.filename or b"libcudart.so" not in info.filename:
                raise RuntimeError(f"Unexpected torch CUDA symbol owner: {name}")
            owners.append(info.base)
        if len(set(owners)) != 1:
            raise RuntimeError("Torch Host registration and error cleanup use different runtimes")
        get_error = runtime.cudaGetLastError
        get_error.argtypes = []
        get_error.restype = ctypes.c_int
    pending = int(get_error())
    if pending not in (0, expected):
        raise RuntimeError(f"Unexpected pending CUDA error during Host registration: {pending}")
    if int(get_error()) != 0:
        raise RuntimeError("CUDA error persists after Host registration error cleanup")


def _cuda_host_register(
    buffer: torch.Tensor, registration_granularity_bytes: int | None = None
) -> None:
    # Avoid oversized cudaHostRegister calls on large host pools.
    cudart = torch.cuda.cudart()
    base = buffer.data_ptr()
    total = buffer.numel() * buffer.element_size()
    # Local MiB override; an unset value preserves the engine's GiB setting.
    chunk_mb = os.environ.get("NHINFER_HICACHE_HOST_REGISTER_CHUNK_MB")
    if chunk_mb is None:
        chunk_limit_bytes = (
            max(envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB.get(), 1) * 1024**3
        )
    else:
        try:
            chunk_limit_mb = int(chunk_mb)
        except ValueError as exc:
            raise ValueError(
                "NHINFER_HICACHE_HOST_REGISTER_CHUNK_MB must be a positive integer"
            ) from exc
        if chunk_limit_mb <= 0:
            raise ValueError(
                "NHINFER_HICACHE_HOST_REGISTER_CHUNK_MB must be a positive integer"
            )
        chunk_limit_bytes = chunk_limit_mb * 1024**2
    # Preserve the legacy single-call behavior unless the caller provides a
    # copy granularity. Splitting an unknown page-first layout at an arbitrary
    # byte offset can make one cudaMemcpyBatchAsync span two registrations.
    chunk_bytes = total
    if registration_granularity_bytes is not None:
        if registration_granularity_bytes <= 0:
            raise ValueError(
                "registration_granularity_bytes must be positive, got "
                f"{registration_granularity_bytes}"
            )
        if registration_granularity_bytes > chunk_limit_bytes:
            raise ValueError(
                "Host registration granularity exceeds the configured chunk limit: "
                f"granularity={registration_granularity_bytes}, "
                f"chunk_limit={chunk_limit_bytes}"
            )
        chunk_bytes = (
            chunk_limit_bytes // registration_granularity_bytes
        ) * registration_granularity_bytes
    registered_ranges: list[tuple[int, int]] = []
    try:
        offset = 0
        while offset < total:
            if len(registered_ranges) >= 32768:
                raise RuntimeError("Host registration exceeds 32768 ranges per buffer")
            size = min(chunk_bytes, total - offset)
            ptr = base + offset
            # Adapt PR #39744: shrink in complete copy units, retain the
            # smaller size, and fail closed on unknown layouts or CUDA errors.
            original_size = size
            granularity = registration_granularity_bytes
            floor = (
                max(1, (4 * 1024**2 + granularity - 1) // granularity) * granularity
                if granularity is not None else size
            )
            while True:
                rc = cudart.cudaHostRegister(ptr, size, 0)
                if int(rc) == 0:
                    break
                # rc=1 is the observed Linux GUP allocation failure. Other
                # errors may indicate a programming/device fault; do not retry.
                if int(rc) == 1:
                    _nhinfer_clear_registration_error(cudart, int(rc))
                if int(rc) != 1 or granularity is None or size <= floor:
                    raise RuntimeError(
                        f"cudaHostRegister failed (rc={int(rc)}, "
                        f"{cudart.cudaGetErrorString(rc)}) at offset={offset} size={size} "
                        f"(total={total}, floor={floor}); Host buffer is not fully pinned"
                    )
                smaller = max(floor, (size // granularity // 2) * granularity)
                logger.warning(
                    "cudaHostRegister degraded: %d -> %d bytes at offset=%d "
                    "(total=%d, granularity=%d)",
                    size, smaller, offset, total, granularity,
                )
                size = smaller
            if size < original_size:
                chunk_bytes = size
            registered_ranges.append((ptr, size))
            offset += size

        # Keep the exact registration bases alive with the tensor. CUDA requires
        # cudaHostUnregister to receive each base pointer, not just the tensor's
        # original base once after several independent registrations.
        setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
    except Exception:
        remaining_ranges = _cuda_host_unregister_ranges(
            cudart, registered_ranges, operation="registration rollback"
        )
        if remaining_ranges:
            setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
        raise


def _cuda_host_unregister_ranges(
    cudart, registered_ranges: list[tuple[int, int]], *, operation: str
) -> list[tuple[int, int]]:
    failed_ranges = []
    for ptr, size in reversed(registered_ranges):
        rc = cudart.cudaHostUnregister(ptr)
        if int(rc) != 0:
            failed_ranges.append((ptr, size))
            logger.warning(
                "cudaHostUnregister failed during %s (rc=%d, %s) "
                "for ptr=%#x size=%d",
                operation,
                rc,
                cudart.cudaGetErrorString(rc),
                ptr,
                size,
            )
    failed_ranges.reverse()
    return failed_ranges


def _cuda_host_unregister(buffer: torch.Tensor) -> None:
    cudart = torch.cuda.cudart()
    registered_ranges = getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is None:
        # Compatibility for buffers registered before range metadata was added.
        registered_ranges = [
            (buffer.data_ptr(), buffer.numel() * buffer.element_size())
        ]
    if not registered_ranges:
        return

    remaining_ranges = _cuda_host_unregister_ranges(
        cudart, registered_ranges, operation="host-pool destroy"
    )
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)


def alloc_with_host_register(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: HostTensorAllocator,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor and register host memory with cudaHostRegister.
    CudaHostRegister only applies when pin_memory=True.
    """
    buffer = allocator.allocate(dims, dtype=dtype, device=device)
    if pin_memory:
        _cuda_host_register(buffer, registration_granularity_bytes)
    return buffer


def alloc_with_pin_memory(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor using PyTorch's built-in pin_memory flag.
    """
    buffer = torch.empty(dims, dtype=dtype, device=device, pin_memory=pin_memory)
    return buffer


ALLOC_MEMORY_FUNCS = defaultdict(
    lambda: alloc_with_host_register,
    {
        "npu": alloc_with_pin_memory,
        "musa": alloc_with_pin_memory,
    },
)
