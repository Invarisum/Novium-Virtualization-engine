"""NumPy oracle: final hidden + head logits for a single token."""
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
eps = meta[a + ".attention.layer_norm_rms_epsilon"]
x = tensor(d, off, infos, "token_embd.weight")[token].astype(np.float32)
for l in range(meta[a + ".block_count"]):
    p = f"blk.{l}."
    xn = rms(x, tensor(d, off, infos, p + "attn_norm.weight"), eps)
    v = (xn @ tensor(d, off, infos, p + "attn_v.weight").T).reshape(kvh, hd)
    attn = np.repeat(v, heads // kvh, axis=0).reshape(-1)
    x = x + attn @ tensor(d, off, infos, p + "attn_output.weight").T
    xn2 = rms(x, tensor(d, off, infos, p + "ffn_norm.weight"), eps)
    g = xn2 @ tensor(d, off, infos, p + "ffn_gate.weight").T
    u = xn2 @ tensor(d, off, infos, p + "ffn_up.weight").T
    x = x + (g / (1 + np.exp(-g)) * u) @ tensor(d, off, infos, p + "ffn_down.weight").T
x = rms(x, tensor(d, off, infos, "output_norm.weight"), eps)
print("final hidden", x[:4].tolist())
if "output.weight" in infos:
    logits = x @ tensor(d, off, infos, "output.weight").T
else:
    logits = tensor(d, off, infos, "token_embd.weight") @ x
if len(sys.argv) > 3:
    logits.astype("<f4").tofile(sys.argv[3])
print("argmax", int(np.argmax(logits)), float(logits.max()))
print("12095", float(logits[12095]))
