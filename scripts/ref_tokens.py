"""NumPy logits oracle for an explicit comma-separated token id list."""
import sys
sys.path.insert(0, "scripts")
from ref_qwen3 import read_gguf, tensor, rms
import numpy as np

path = sys.argv[1]
ids = [int(x) for x in sys.argv[2].split(",")]
out = sys.argv[3] if len(sys.argv) > 3 else None

d, off, meta, infos = read_gguf(path)
a = meta["general.architecture"]
heads = meta[a + ".attention.head_count"]
kvh = meta.get(a + ".attention.head_count_kv", heads)
hd = meta[a + ".attention.key_length"]
eps = meta.get(a + ".attention.layer_norm_rms_epsilon", 1e-6)
theta = meta.get(a + ".rope.freq_base", 1e6)
n = len(ids)
qdim = heads * hd
freqs = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))

T = lambda name: tensor(d, off, infos, name)
emb = T("token_embd.weight")
x = emb[ids].astype(np.float32)
for layer in range(meta[a + ".block_count"]):
    p = f"blk.{layer}."
    xn = np.stack([rms(t, T(p + "attn_norm.weight"), eps) for t in x])
    q = (xn @ T(p + "attn_q.weight").T).reshape(n, heads, hd)
    k = (xn @ T(p + "attn_k.weight").T).reshape(n, kvh, hd)
    v = (xn @ T(p + "attn_v.weight").T).reshape(n, kvh, hd)
    qn, kn = T(p + "attn_q_norm.weight"), T(p + "attn_k_norm.weight")
    q = np.stack([[rms(h, qn, eps) for h in row] for row in q])
    k = np.stack([[rms(h, kn, eps) for h in row] for row in k])
    half = hd // 2
    for pos in range(n):
        ang = pos * freqs
        cos, sin = np.cos(ang), np.sin(ang)
        for arr in (q, k):
            aa, bb = arr[pos, :, :half].copy(), arr[pos, :, half:].copy()
            arr[pos, :, :half] = aa * cos - bb * sin
            arr[pos, :, half:] = bb * cos + aa * sin
    attn = np.zeros((n, heads, hd), dtype=np.float32)
    mask = np.triu(np.ones((n, n), dtype=bool), 1)
    for h in range(heads):
        kh = h // (heads // kvh)
        scores = q[:, h, :] @ k[:, kh, :].T / np.sqrt(hd)
        scores = scores.copy()
        scores[mask] = -1e9
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        attn[:, h, :] = probs @ v[:, kh, :]
    o = attn.reshape(n, qdim) @ T(p + "attn_output.weight").T
    x = x + o
    xn2 = np.stack([rms(t, T(p + "ffn_norm.weight"), eps) for t in x])
    g = xn2 @ T(p + "ffn_gate.weight").T
    u = xn2 @ T(p + "ffn_up.weight").T
    x = x + (g / (1 + np.exp(-g)) * u) @ T(p + "ffn_down.weight").T
hidden = x[-1].copy()
x = rms(x[-1], T("output_norm.weight"), eps)
logits = emb @ x
if out:
    logits.astype("<f4").tofile(out)
    hidden.astype("<f4").tofile(out + ".hidden")
print("argmax", int(np.argmax(logits)), float(logits.max()))
