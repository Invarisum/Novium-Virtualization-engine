"""Single-token per-layer hidden dump (NumPy oracle) for GGUF Qwen3."""
import sys
sys.path.insert(0, "scripts")
from ref_qwen3 import read_gguf, tensor, rms
import numpy as np

path = sys.argv[1]
token = int(sys.argv[2]) if len(sys.argv) > 2 else 785
d, off, meta, infos = read_gguf(path)
a = meta["general.architecture"]
dim = meta[a + ".embedding_length"]
heads = meta[a + ".attention.head_count"]
kvh = meta.get(a + ".attention.head_count_kv", heads)
hd = meta[a + ".attention.key_length"]
inter = meta[a + ".feed_forward_length"]
eps = meta[a + ".attention.layer_norm_rms_epsilon"]
x = tensor(d, off, infos, "token_embd.weight")[token].astype(np.float32)
for l in range(meta[a + ".block_count"]):
    p = f"blk.{l}."
    xn = rms(x, tensor(d, off, infos, p + "attn_norm.weight"), eps)
    q = (xn @ tensor(d, off, infos, p + "attn_q.weight").T).reshape(heads, hd)
    k = (xn @ tensor(d, off, infos, p + "attn_k.weight").T).reshape(kvh, hd)
    v = (xn @ tensor(d, off, infos, p + "attn_v.weight").T).reshape(kvh, hd)
    q = np.stack([rms(h, tensor(d, off, infos, p + "attn_q_norm.weight"), eps) for h in q])
    k = np.stack([rms(h, tensor(d, off, infos, p + "attn_k_norm.weight"), eps) for h in k])
    attn = np.repeat(v, heads // kvh, axis=0).reshape(-1)
    x = x + attn @ tensor(d, off, infos, p + "attn_output.weight").T
    xn2 = rms(x, tensor(d, off, infos, p + "ffn_norm.weight"), eps)
    g = xn2 @ tensor(d, off, infos, p + "ffn_gate.weight").T
    u = xn2 @ tensor(d, off, infos, p + "ffn_up.weight").T
    x = x + (g / (1 + np.exp(-g)) * u) @ tensor(d, off, infos, p + "ffn_down.weight").T
    print(l, x[:4].tolist())
