"""Colab T4 validation for the v2 CUDA-core path.

Usage in a single Colab cell:
  !wget -q https://raw.githubusercontent.com/Invarisum/Novium-Virtualization-engine/master/scripts/colab_run.py -O /content/colab_run.py && python /content/colab_run.py
"""
import os
import subprocess
import time

import torch

print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)


def sh(cmd, timeout=3600, tail=25):
    print("$", cmd, flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=timeout)
        out, code = r.stdout, r.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout or "") + "\nTIMEOUT", -1
    print("\n".join(out.splitlines()[-tail:]), flush=True)
    print("[exit=%s elapsed=%.0fs]" % (code, time.time() - t0), flush=True)
    return code


sh("which nvcc; nvcc --version | tail -3")
if not os.path.exists("/root/.cargo/bin/cargo"):
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable", timeout=1200, tail=6)
if not os.path.exists("/content/nve/Cargo.toml"):
    sh("git clone -q https://github.com/Invarisum/Novium-Virtualization-engine.git /content/nve", timeout=600)
os.chdir("/content/nve")
sh("git log --oneline -1")
sh("nvcc -ptx -arch=sm_75 -o kernels.ptx cxx/cuda/fused_kernels.cu", timeout=600, tail=8)
sh("/root/.cargo/bin/cargo build --release -q -p novium-virt-cli --bin nve", timeout=2400, tail=10)
if not os.path.exists("ds.gguf"):
    sh("wget -q https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF/resolve/main/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf -O ds.gguf", timeout=3600, tail=5)
print("model", os.path.getsize("ds.gguf") / 2**30 if os.path.exists("ds.gguf") else "MISSING", flush=True)
sh(
    'NVE_PTX_FILE=/content/nve/kernels.ptx CUDA_VISIBLE_DEVICES=0 '
    './target/release/nve generate --model ds.gguf '
    '--prompt "The capital of France is" --max-tokens 8 --temperature 0 '
    '--gpu-inference --gpu-v2',
    timeout=1800, tail=30,
)
print("=== DONE ===", flush=True)
