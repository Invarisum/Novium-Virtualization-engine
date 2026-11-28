"""Colab entry point: download two small GGUFs and generate tokens on one T4.

  python -m nve_mini.run --model qwen
  python -m nve_mini.run --model olmoe
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cupy as cp

MODELS = {
    "qwen": (
        "bartowski/Qwen_Qwen3-0.6B-GGUF",
        "Qwen_Qwen3-0.6B-Q4_K_M.gguf",
        "The capital of France is",
    ),
    "olmoe": (
        "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF",
        "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf",
        "The capital of France is",
    ),
}


def fetch(key: str) -> Path:
    repo, filename, _ = MODELS[key]
    local = Path("/content/models") / filename
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.exists() and local.stat().st_size > 1_000_000:
        print(f"[model] cached {local}", flush=True)
        return local
    from huggingface_hub import hf_hub_download

    print(f"[model] downloading {repo}/{filename}", flush=True)
    p = hf_hub_download(repo_id=repo, filename=filename, local_dir=str(local.parent))
    print(f"[model] got {p}", flush=True)
    return Path(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="qwen")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=256)
    args = ap.parse_args()

    print("[gpu]", cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
    from .engine import Model

    path = fetch(args.model)
    t0 = time.time()
    m = Model(str(path), max_ctx=args.ctx)
    print(f"[load] {time.time()-t0:.1f}s arch={m.arch} layers={m.n_layers} "
          f"experts={m.experts} dim={m.dim} vocab={m.vocab} kernel={m.k.mode}", flush=True)

    prompt = MODELS[args.model][2]
    ids = m.tok.encode(prompt)
    print(f"[prompt] {ids} -> {m.tok.decode(ids)!r}", flush=True)
    t0 = time.time()
    out = m.generate(ids, args.tokens)
    dt = time.time() - t0
    print(f"[output] {m.tok.decode(out)!r}", flush=True)
    print(f"[done] {args.tokens} tokens in {dt:.1f}s ({args.tokens/dt:.2f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
