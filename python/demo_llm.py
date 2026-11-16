#!/usr/bin/env python3
"""Demo: load a GGUF model and generate text via the Novium LLM engine."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "target", "python"))

try:
    from novium_virt import PyInferenceEngine
except ImportError:
    print("Error: novium_virt module not found. Build with: cargo build -p novium-virt-llm --features python")
    sys.exit(1)


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <model.gguf> [prompt]")
        sys.exit(1)

    model_path = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 else "Hello"

    vocab = ["<s>", "</s>", "Hello", " world", "the", "a", "is", "are"]
    scores = [0.0] * len(vocab)

    engine = PyInferenceEngine(
        model_path=model_path,
        vocab=vocab,
        scores=scores,
        bos_token=0,
        eos_token=1,
        kv_blocks=256,
        kv_block_size=256,
    )

    tokens = engine.encode(prompt)
    print(f"Encoded: {tokens}")

    output = engine.generate(prompt, max_tokens=32)
    print(f"Generated: {output}")


if __name__ == "__main__":
    main()
