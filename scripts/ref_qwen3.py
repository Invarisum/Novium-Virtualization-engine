"""Minimal NumPy reference forward for GGUF Qwen3 dense models (BF16/F32).

Usage: python scripts/ref_qwen3.py model.gguf "The capital of France is"
Prints top-5 next tokens predicted by the reference implementation.
"""
import sys
import struct
import numpy as np


def read_gguf(path):
    with open(path, "rb") as f:
        d = f.read()
    pos = 0

    def u32():
        nonlocal pos
        v = struct.unpack_from("<I", d, pos)[0]
        pos += 4
        return v

    def u64():
        nonlocal pos
        v = struct.unpack_from("<Q", d, pos)[0]
        pos += 8
        return v

    def st():
        nonlocal pos
        n = u64()
        s = d[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return s

    def skip(t):
        nonlocal pos
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            pos += sizes[t]
        elif t == 8:
            st()
        elif t == 9:
            et = u32()
            n = u64()
            for _ in range(n):
                skip(et)
        else:
            raise ValueError(t)

    assert d[:4] == b"GGUF"
    pos = 4
    ver, nt, nk = u32(), u64(), u64()
    meta = {}
    for _ in range(nk):
        k = st()
        t = u32()
        if t == 4:
            meta[k] = u32()
        elif t == 6:
            meta[k] = struct.unpack_from("<f", d, pos)[0]
            pos += 4
        elif t == 8:
            meta[k] = st()
        elif t == 10:
            meta[k] = u64()
        else:
            skip(t)
    infos = {}
    for _ in range(nt):
        name = st()
        nd = u32()
        dims = [u64() for _ in range(nd)]
        typ = u32()
        off = u64()
        infos[name] = (dims, typ, off)
    align = meta.get("general.alignment", 32)
    data_off = (pos + align - 1) // align * align
    return d, data_off, meta, infos


def tensor(d, data_off, infos, name):
    dims, typ, off = infos[name]
    if typ not in (0, 30):
        raise ValueError(f"unsupported type {typ} for {name}")
    n = int(np.prod(dims))
    raw = np.frombuffer(d, dtype=np.uint8, count=n * (4 if typ == 0 else 2),
                        offset=data_off + off)
    # GGUF dims are [fastest, ...], NumPy is row-major: reverse them.
    shape = tuple(reversed(dims))
    if typ == 0:
        return raw.view("<f4").astype(np.float32).reshape(shape)
    u16 = raw.view("<u2").astype(np.uint32)
    return ((u16 << 16).view("<f4")).reshape(shape)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * w


def main():
    path, text = sys.argv[1], sys.argv[2]
    d, data_off, meta, infos = read_gguf(path)
    arch = meta["general.architecture"]
    dim = meta[f"{arch}.embedding_length"]
    layers = meta[f"{arch}.block_count"]
    heads = meta[f"{arch}.attention.head_count"]
    kv_heads = meta.get(f"{arch}.attention.head_count_kv", heads)
    head_dim = meta[f"{arch}.attention.key_length"]
    inter = meta[f"{arch}.feed_forward_length"]
    eps = meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    theta = meta.get(f"{arch}.rope.freq_base", 1e6)

    def T(name):
        return tensor(d, data_off, infos, name)

    # tokenizer encoded ids for the demo prompt (from the engine's tokenizer)
    tokens = [785, 6722, 315, 9625, 374]
    emb = T("token_embd.weight")
    seq = emb[tokens].astype(np.float32)
    x = seq
    n_tokens = len(tokens)
    qdim = heads * head_dim
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    for layer in range(layers):
        p = f"blk.{layer}."
        xn = np.stack([rms(t, T(p + "attn_norm.weight"), eps) for t in x])
        q = (xn @ T(p + "attn_q.weight").T).reshape(n_tokens, heads, head_dim)
        k = (xn @ T(p + "attn_k.weight").T).reshape(n_tokens, kv_heads, head_dim)
        v = (xn @ T(p + "attn_v.weight").T).reshape(n_tokens, kv_heads, head_dim)
        qn, kn = T(p + "attn_q_norm.weight"), T(p + "attn_k_norm.weight")
        q = np.stack([[rms(h, qn, eps) for h in row] for row in q])
        k = np.stack([[rms(h, kn, eps) for h in row] for row in k])
        # Qwen uses half-split rotate_half RoPE, not adjacent-pair rotation.
        half = head_dim // 2
        for pos in range(n_tokens):
            ang = pos * freqs
            cos, sin = np.cos(ang), np.sin(ang)
            for arr in (q, k):
                a, b = arr[pos, :, :half].copy(), arr[pos, :, half:].copy()
                arr[pos, :, :half] = a * cos - b * sin
                arr[pos, :, half:] = b * cos + a * sin
        attn = np.zeros((n_tokens, heads, head_dim), dtype=np.float32)
        mask = np.triu(np.ones((n_tokens, n_tokens), dtype=bool), 1)
        for h in range(heads):
            kh = h // (heads // kv_heads)
            scores = q[:, h, :] @ k[:, kh, :].T / np.sqrt(head_dim)
            scores = scores.copy()
            scores[mask] = -1e9
            probs = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            attn[:, h, :] = probs @ v[:, kh, :]
        o = attn.reshape(n_tokens, qdim) @ T(p + "attn_output.weight").T
        x = x + o
        xn2 = np.stack([rms(t, T(p + "ffn_norm.weight"), eps) for t in x])
        gate = xn2 @ T(p + "ffn_gate.weight").T
        up = xn2 @ T(p + "ffn_up.weight").T
        h = (gate / (1 + np.exp(-gate))) * up
        x = x + h @ T(p + "ffn_down.weight").T
    x = rms(x[-1], T("output_norm.weight"), eps)
    if "output.weight" in infos:
        logits = x @ T("output.weight").T
    else:
        logits = emb @ x
    if len(sys.argv) > 3:
        logits.astype("<f4").tofile(sys.argv[3])
    ids = np.argsort(-logits)[:5]
    for i in ids:
        print(i, float(logits[i]))
    print("probe 12095", float(logits[12095]), "rank", int((logits > logits[12095]).sum()))


if __name__ == "__main__":
    main()
