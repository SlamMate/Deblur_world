#!/usr/bin/env python3
"""Decisive pre-flight: does the prebuilt mamba_ssm/causal_conv1d wheel
actually have a usable CUDA kernel on whatever GPU all6000 hands us?

The wheels ship SASS for sm_75/80/86. all6000's rtx_6000 is sm_89 (Ada)
per memory -- OUTSIDE that set. sm_89 > sm_86 can sometimes JIT from
embedded PTX, but only if the wheel carries compute_86 PTX. The only way
to know is to actually run the selective-scan CUDA kernel here.
Exit 0 = mamba works on this arch -> safe to commit long jobs.
Exit 1 = "no kernel image" / failure -> do NOT waste the all6000 quota.
"""
import subprocess, sys, traceback

print("=== nvidia-smi -L ===", flush=True)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)

import torch
print(f"torch {torch.__version__}  cuda_avail={torch.cuda.is_available()}", flush=True)
if not torch.cuda.is_available():
    print("SMOKE FAIL: no CUDA device", flush=True)
    sys.exit(1)
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f"device='{name}'  compute_capability=sm_{cap[0]}{cap[1]}", flush=True)

try:
    import mamba_ssm, causal_conv1d  # noqa: F401
    print(f"mamba_ssm={mamba_ssm.__version__}  causal_conv1d imported", flush=True)
    from mamba_ssm import Mamba
    m = Mamba(d_model=64, d_state=16, d_conv=4, expand=2).to("cuda").eval()
    x = torch.randn(2, 16, 64, device="cuda")
    with torch.no_grad():
        y = m(x)               # <-- triggers selective_scan_cuda kernel
    torch.cuda.synchronize()
    assert y.shape == x.shape, f"bad output shape {y.shape}"
    print(f"forward OK, out={tuple(y.shape)}  mean={y.float().mean().item():.4f}", flush=True)
    print(f"SMOKE PASS: mamba CUDA kernel works on {name} (sm_{cap[0]}{cap[1]})", flush=True)
    sys.exit(0)
except Exception:
    traceback.print_exc()
    print(f"SMOKE FAIL: mamba kernel unusable on {name} (sm_{cap[0]}{cap[1]})", flush=True)
    sys.exit(1)
