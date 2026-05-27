# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
CUDA UVM (Unified Virtual Memory) allocator for vLLM.

This module provides a custom CUDA memory allocator that uses cudaMallocManaged
to enable memory oversubscription - allocating more GPU memory than physically
available by using CPU memory as backing store.

Usage:
    # Enable UVM before any CUDA operations
    from vllm.device_allocator.uvm import enable_uvm_allocator

    # Option 1: Call explicitly
    enable_uvm_allocator()

    # Option 2: Set environment variable VLLM_USE_UVM=1

Example:
    VLLM_USE_UVM=1 python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-2-7b-hf

Note:
    UVM allows running models larger than GPU memory, but with significant
    performance overhead due to page migration between CPU and GPU.
    This is useful for:
    - Testing large models on smaller GPUs
    - Development and debugging
    - Scenarios where memory > throughput

Warning:
    UVM mode is NOT recommended for production use due to:
    - Unpredictable latency from page faults
    - Lower throughput compared to native GPU memory
    - Potential compatibility issues with CUDA graphs
"""

import ctypes
import os
from dataclasses import dataclass
from contextlib import contextmanager
from typing import Any, Optional

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Global state
_uvm_enabled = False


@dataclass
class UvmPoolData:
    allocator: Any
    mem_pool: Any


class UvmAllocator:
    """Singleton UVM allocator manager with scoped MemPool contexts."""

    instance: "UvmAllocator | None" = None
    default_tag: str = "default"

    @staticmethod
    def get_instance() -> "UvmAllocator":
        assert UvmAllocator.instance is not None, (
            "UVM allocator is not initialized. "
            "Call enable_uvm_allocator() before using UvmAllocator."
        )
        return UvmAllocator.instance

    def __init__(self, lib: ctypes.CDLL, lib_path: str):
        self.lib = lib
        self.lib_path = lib_path
        self.current_tag: str = UvmAllocator.default_tag
        self.pool_data_by_tag: dict[str, UvmPoolData] = {}

    def configure(self, enable_prefetch: bool, verbose: bool,
                  cpu_preferred: bool = False) -> None:
        self.lib.uvm_set_prefetch(1 if enable_prefetch else 0)
        self.lib.uvm_set_verbose(1 if verbose else 0)
        self.lib.uvm_set_cpu_preferred(1 if cpu_preferred else 0)

    def _get_or_create_pool_data(self, tag: str) -> UvmPoolData:
        data = self.pool_data_by_tag.get(tag)
        if data is not None:
            return data

        allocator = torch.cuda.memory.CUDAPluggableAllocator(
            self.lib_path, "uvm_malloc", "uvm_free"
        )
        mem_pool = torch.cuda.memory.MemPool(allocator.allocator())
        data = UvmPoolData(allocator=allocator, mem_pool=mem_pool)
        self.pool_data_by_tag[tag] = data
        return data

    @contextmanager
    def use_memory_pool(self, tag: str | None = None):
        if tag is None:
            tag = UvmAllocator.default_tag
        assert isinstance(tag, str)

        old_tag = self.current_tag
        self.current_tag = tag
        data = self._get_or_create_pool_data(tag)
        try:
            with torch.cuda.memory.use_mem_pool(data.mem_pool):
                yield
        finally:
            self.current_tag = old_tag

    def get_stats(self) -> dict:
        return {
            "allocated_bytes": self.lib.uvm_get_allocated_bytes(),
            "peak_bytes": self.lib.uvm_get_peak_allocated_bytes(),
            "num_allocs": self.lib.uvm_get_num_allocs(),
            "num_frees": self.lib.uvm_get_num_frees(),
            "enabled": True,
        }

    def reset_peak_stats(self) -> None:
        self.lib.uvm_reset_peak_stats()

    def reset_all_stats(self) -> None:
        self.lib.uvm_reset_all_stats()

    def get_current_usage(self) -> int:
        return int(self.lib.uvm_get_allocated_bytes())


def find_uvm_allocator_library() -> Optional[str]:
    """
    Find the UVM allocator shared library.

    Returns:
        Path to the library if found, None otherwise.
    """
    # Try to find the library in common locations
    import vllm

    vllm_path = os.path.dirname(vllm.__file__)

    # Possible library names and locations
    lib_names = [
        "uvm_allocator.abi3.so",  # ABI3 build (most common)
        "uvm_allocator.so",
        "libuvm_allocator.so",
    ]
    search_paths = [
        vllm_path,  # Installed location
        os.path.join(vllm_path, ".."),  # Development location
        os.path.dirname(os.path.abspath(__file__)),  # Same directory
    ]

    for path in search_paths:
        for lib_name in lib_names:
            lib_path = os.path.join(path, lib_name)
            if os.path.exists(lib_path):
                return lib_path

    # Try to find using /proc/self/maps (similar to cumem allocator)
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                if "uvm_allocator" in line:
                    start = line.index("/")
                    return line[start:].strip()
    except (FileNotFoundError, ValueError):
        pass

    return None


def load_uvm_library() -> ctypes.CDLL:
    """
    Load the UVM allocator library and set up function signatures.

    Returns:
        CDLL handle to the library.

    Raises:
        RuntimeError: If library cannot be found or loaded.
    """
    lib_path = find_uvm_allocator_library()

    if lib_path is None:
        raise RuntimeError(
            "UVM allocator library not found. "
            "Please ensure vLLM is built with UVM support enabled. "
            "The library should be at: <vllm_path>/uvm_allocator.so"
        )

    logger.info("Loading UVM allocator library from: %s", lib_path)

    try:
        lib = ctypes.CDLL(lib_path)
    except OSError as e:
        raise RuntimeError(f"Failed to load UVM allocator library: {e}") from e

    # Define function signatures for statistics API
    lib.uvm_get_allocated_bytes.restype = ctypes.c_size_t
    lib.uvm_get_allocated_bytes.argtypes = []

    lib.uvm_get_peak_allocated_bytes.restype = ctypes.c_size_t
    lib.uvm_get_peak_allocated_bytes.argtypes = []

    lib.uvm_get_num_allocs.restype = ctypes.c_size_t
    lib.uvm_get_num_allocs.argtypes = []

    lib.uvm_get_num_frees.restype = ctypes.c_size_t
    lib.uvm_get_num_frees.argtypes = []

    lib.uvm_reset_peak_stats.restype = None
    lib.uvm_reset_peak_stats.argtypes = []

    lib.uvm_reset_all_stats.restype = None
    lib.uvm_reset_all_stats.argtypes = []

    lib.uvm_set_prefetch.restype = None
    lib.uvm_set_prefetch.argtypes = [ctypes.c_int]

    lib.uvm_set_verbose.restype = None
    lib.uvm_set_verbose.argtypes = [ctypes.c_int]

    lib.uvm_set_cpu_preferred.restype = None
    lib.uvm_set_cpu_preferred.argtypes = [ctypes.c_int]

    return lib


def enable_uvm_allocator(
    enable_prefetch: bool = False,
    verbose: bool = False,
    cpu_preferred: bool = False,
) -> bool:
    """
    Prepare the UVM allocator and bind it to a dedicated CUDA MemPool.

    Args:
        enable_prefetch: If True, prefetch allocations to GPU after allocation.
            This can improve performance but uses more GPU memory.
        verbose: If True, log large allocations to stderr.
        cpu_preferred: If True, advise driver to keep managed pages on CPU.
            Recommended on NVIDIA driver >= 575 to prevent GPU memory
            exhaustion from non-evictable managed pages. Pages still
            migrate to GPU on access via page faults.

    Returns:
        True if UVM was enabled successfully, False otherwise.

    Raises:
        RuntimeError: If UVM allocator library is not available.
    """
    global _uvm_enabled

    if _uvm_enabled:
        logger.warning("UVM allocator is already enabled")
        return True

    # Check if CUDA is available
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available, UVM allocator cannot be enabled")
        return False

    # Load the library and resolve the .so path used by pluggable allocator.
    lib = load_uvm_library()
    lib_path = find_uvm_allocator_library()
    if lib_path is None:
        raise RuntimeError("UVM allocator library not found")

    try:
        allocator = UvmAllocator(lib, lib_path)
        allocator.configure(enable_prefetch=enable_prefetch, verbose=verbose,
                            cpu_preferred=cpu_preferred)
        # Initialize default pool eagerly so early allocations can enter UVM
        # context without extra setup.
        allocator._get_or_create_pool_data(UvmAllocator.default_tag)
        UvmAllocator.instance = allocator
        _uvm_enabled = True
        logger.info("UVM allocator enabled successfully (MemPool mode)")
        return True

    except Exception as e:
        logger.error("Failed to enable UVM allocator: %s", e)
        raise RuntimeError(f"Failed to enable UVM allocator: {e}") from e


def is_uvm_enabled() -> bool:
    """Check if UVM allocator is currently enabled."""
    return _uvm_enabled


@contextmanager
def use_uvm_memory_pool(tag: str | None = None):
    """Use UVM allocator through a scoped CUDA MemPool context."""
    if not _uvm_enabled:
        yield
        return

    with UvmAllocator.get_instance().use_memory_pool(tag=tag):
        yield


def get_uvm_stats() -> dict:
    """
    Get UVM memory statistics.

    Returns:
        Dictionary with memory statistics:
        - allocated_bytes: Current allocated bytes
        - peak_bytes: Peak allocated bytes
        - num_allocs: Total number of allocations
        - num_frees: Total number of frees
    """
    if not _uvm_enabled or UvmAllocator.instance is None:
        return {
            "allocated_bytes": 0,
            "peak_bytes": 0,
            "num_allocs": 0,
            "num_frees": 0,
            "enabled": False,
        }

    return UvmAllocator.get_instance().get_stats()


def reset_uvm_peak_stats() -> None:
    """Reset peak memory statistics to current allocation."""
    if UvmAllocator.instance is not None:
        UvmAllocator.get_instance().reset_peak_stats()


def reset_uvm_all_stats() -> None:
    """Reset all memory statistics."""
    if UvmAllocator.instance is not None:
        UvmAllocator.get_instance().reset_all_stats()


def prefetch_to_device(tensor: torch.Tensor, device: int = 0) -> None:
    """
    Prefetch a UVM tensor to the specified GPU device.

    This can improve performance by proactively moving data to GPU
    before it's needed.

    Args:
        tensor: The tensor to prefetch (must be on CUDA)
        device: Target GPU device ID
    """
    if not _uvm_enabled:
        return

    if not tensor.is_cuda:
        logger.warning("Cannot prefetch non-CUDA tensor")
        return

    if UvmAllocator.instance is None:
        return

    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    stream = torch.cuda.current_stream().cuda_stream
    UvmAllocator.get_instance().lib.uvm_prefetch(
        ctypes.c_void_p(ptr),
        ctypes.c_size_t(size),
        ctypes.c_int(device),
        ctypes.c_void_p(stream),
    )


def set_preferred_location(tensor: torch.Tensor, device: int) -> None:
    """
    Set the preferred location for a UVM tensor.

    Args:
        tensor: The tensor to configure
        device: Preferred device (-1 for CPU, >= 0 for GPU)
    """
    if not _uvm_enabled or UvmAllocator.instance is None:
        return

    if not tensor.is_cuda:
        return

    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    UvmAllocator.get_instance().lib.uvm_advise(
        ctypes.c_void_p(ptr),
        ctypes.c_size_t(size),
        ctypes.c_int(2),  # cudaMemAdviseSetPreferredLocation
        ctypes.c_int(device),
    )


@contextmanager
def uvm_memory_tracking():
    """
    Context manager for tracking UVM memory usage within a block.

    Example:
        with uvm_memory_tracking() as tracker:
            # Do some operations
            pass
        print(f"Peak memory: {tracker['peak_bytes'] / 1e9:.2f} GB")
    """
    if not _uvm_enabled:
        yield {"enabled": False}
        return

    reset_uvm_peak_stats()
    stats_before = get_uvm_stats()

    result = {
        "enabled": True,
        "start_bytes": stats_before["allocated_bytes"],
    }

    try:
        yield result
    finally:
        stats_after = get_uvm_stats()
        result["end_bytes"] = stats_after["allocated_bytes"]
        result["peak_bytes"] = stats_after["peak_bytes"]
        result["delta_bytes"] = (
            stats_after["allocated_bytes"] - stats_before["allocated_bytes"]
        )
        result["allocations"] = (
            stats_after["num_allocs"] - stats_before["num_allocs"]
        )


def maybe_enable_uvm_from_env() -> bool:
    """
    Enable UVM allocator if VLLM_USE_UVM environment variable is set.

    This is called automatically during vLLM initialization.

    Returns:
        True if UVM was enabled, False otherwise.
    """
    if os.environ.get("VLLM_USE_UVM", "0").lower() in ("1", "true", "yes"):
        enable_prefetch = os.environ.get(
            "VLLM_UVM_PREFETCH", "0"
        ).lower() in ("1", "true", "yes")
        verbose = os.environ.get(
            "VLLM_UVM_VERBOSE", "0"
        ).lower() in ("1", "true", "yes")
        cpu_preferred = os.environ.get(
            "VLLM_UVM_CPU_PREFERRED", "1"
        ).lower() in ("1", "true", "yes")

        try:
            enable_uvm_allocator(enable_prefetch=enable_prefetch, verbose=verbose,
                                 cpu_preferred=cpu_preferred)
            return True
        except Exception as e:
            logger.error("Failed to enable UVM allocator from environment: %s", e)
            return False

    return False
