"""Keep CUDA Graph collectives compatible with older NCCL releases."""

import ctypes
import os

import torch


def _runtime_nccl_version() -> int | None:
    # Query the NCCL already loaded by PyTorch without opening another library.
    try:
        library = ctypes.CDLL("libnccl.so.2", mode=os.RTLD_NOLOAD)
        version = ctypes.c_int()
        get_version = library.ncclGetVersion
        get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_version.restype = ctypes.c_int
        if get_version(ctypes.byref(version)) == 0:
            return version.value
    except (AttributeError, OSError):
        pass
    try:
        major, minor, patch = torch.cuda.nccl.version()[:3]
        return major * 10000 + minor * 100 + patch
    except (AttributeError, RuntimeError):
        return None


def configure_nccl_graph_registration() -> None:
    """Apply the IPC-registration workaround before initializing NCCL."""
    version = _runtime_nccl_version()
    # NCCL 2.32.3 fixes reuse of IPC mappings for buffer views (NVIDIA/nccl#2362).
    if version is None or version >= 23203:
        return
    if os.environ.get("NCCL_GRAPH_REGISTER") not in (None, "0"):
        raise RuntimeError(
            "Set NCCL_GRAPH_REGISTER=0 or use NCCL 2.32.3+ for CUDA Graph collectives."
        )
    os.environ["NCCL_GRAPH_REGISTER"] = "0"
