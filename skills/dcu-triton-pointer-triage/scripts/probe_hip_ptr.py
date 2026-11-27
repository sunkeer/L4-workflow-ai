"""Baseline: can hipPointerGetAttribute resolve ordinary torch tensors here?

This replicates exactly the check in
triton/backends/hcu/driver.py -> hipPointerGetAttribute(HIP_POINTER_ATTRIBUTE_DEVICE_POINTER)
"""
import ctypes
import os

import torch

print("torch", torch.__version__, "device_count", torch.cuda.device_count())
print("PYTORCH_HIP_ALLOC_CONF =", os.environ.get("PYTORCH_HIP_ALLOC_CONF"))
print("PYTORCH_CUDA_ALLOC_CONF =", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))

lib = None
for soname in ("libamdhip64.so", "libamdhip64.so.5", "libamdhip64.so.4"):
    try:
        lib = ctypes.CDLL(soname)
        print("loaded", soname)
        break
    except OSError as exc:
        print("fail", soname, exc)

lib.hipPointerGetAttribute.restype = ctypes.c_int
lib.hipPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]


def probe(t, label, attr=3):
    out = ctypes.c_uint64(0)
    rc = lib.hipPointerGetAttribute(ctypes.byref(out), ctypes.c_int(attr),
                                    ctypes.c_void_p(t.data_ptr()))
    print(f"  {label:34s} device={t.device} shape={tuple(t.shape)} "
          f"ptr={hex(t.data_ptr())} attr={attr} rc={rc} out={hex(out.value)}")
    return rc


for dev in range(torch.cuda.device_count()):
    torch.cuda.set_device(dev)
    print(f"--- cuda:{dev} (current={torch.cuda.current_device()}) ---")
    t = torch.empty(16384, 2048, dtype=torch.bfloat16, device=f"cuda:{dev}")
    probe(t, "empty bf16 [16384,2048]")
    for a in (1, 2, 3, 4):
        probe(t, "  attr sweep", a)
    del t
    torch.cuda.empty_cache()

print("--- cross-device check ---")
if torch.cuda.device_count() >= 2:
    torch.cuda.set_device(0)
    t1 = torch.empty(1024, 1024, dtype=torch.bfloat16, device="cuda:1")
    r = probe(t1, "cuda:1 tensor while current=0")
    print("   -> cross-device hipPointerGetAttribute rc =", r,
          "(0=success, 1=hipErrorInvalidValue)")

print("--- cpu tensor (expected to fail) ---")
tc = torch.empty(16, 16, dtype=torch.bfloat16)
print("  cpu tensor ptr =", hex(tc.data_ptr()))
out = ctypes.c_uint64(0)
rc = lib.hipPointerGetAttribute(ctypes.byref(out), ctypes.c_int(3),
                                ctypes.c_void_p(tc.data_ptr()))
print("  cpu rc =", rc, "(1 = hipErrorInvalidValue => the exact error message)")
