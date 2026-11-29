"""NumPy forward of DeepSeek-V2-Lite for validating the Python prototype."""
import sys, numpy as np, time
sys.path.insert(0, '/home/uchiha/Novium/NVE/python')
from deepseek_v2 import GGUF, dequant, BPE

P = '/media/uchiha/NVE_D/nve/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf'
g = GGUF(P)
m = g.meta
arch = m['general.architecture']
kv = lambda k, d=None: m.get(f'{arch}.{k}', m.get(k, d))
n_layer = int(kv('block_count')); hidden = int(kv('embedding_length'))
n_head = int(kv('attention.head_count')); kv_lora = int(kv('attention.kv_lora_rank'))
rope_dim = int(kv('rope.dimension_count')); key_len = int(kv('attention.key_length'))
val_len = int(kv('attention.value_length')); topk = int(kv('expert_used_count'))
n_shared = int(kv('expert_shared_count')); dense = int(kv('leading_dense_block_count'))
factor = float(kv('rope.scaling.factor', 1.0)); theta = float(kv('rope.freq_base', 10000.0))
log_mul = float(kv('rope.scaling.yarn_log_mul', 1.0))
orig_ctx = int(kv('rope.scaling.original_context_length', 4096))
nope = key_len - rope_dim
print('CFG', n_layer, hidden, n_head, kv_lora, rope_dim, key_len, val_len, topk, n_shared, dense, factor, flush=True)

def W(name):
    dt, sh, _ = g.tensors[name]
    return dequant(dt, g.raw(name), sh).astype(np.float32)

def sliceW(name, e):
    dt, sh, _ = g.tensors[name]
    per = int(np.prod(sh[1:]))
    return dequant(dt, g.raw_slice(name, e * per, per), sh[1:]).astype(np.float32)

def rms(x, w, eps=1e-6):
    return x / np.sqrt((x*x).mean(-1, keepdims=True) + eps) * w

inv = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
# llama.cpp DeepSeek-V2 YaRN: low dims extrapolate, high dims interpolate.
freq_scale = 1.0 / factor
get_mscale = lambda sc, mm: 1.0 if sc <= 1 else 0.1 * mm * np.log(sc) + 1.0
yarn_attn = get_mscale(factor, log_mul) / get_mscale(factor, log_mul)
yarn_attn /= 1.0 + 0.1 * np.log(factor)
mscale_rope = yarn_attn * (1.0 + 0.1 * np.log(factor))
mscale_full = yarn_attn * (1.0 + 0.1 * np.log(factor)) * (1.0 + 0.1 * log_mul * np.log(factor))
kq_scale = mscale_full**2 / np.sqrt(key_len)
low = rope_dim * np.log(orig_ctx / (32.0 * 2 * np.pi)) / (2 * np.log(theta))
high = rope_dim * np.log(orig_ctx / (1.0 * 2 * np.pi)) / (2 * np.log(theta))
dims = np.arange(rope_dim // 2)
ramp = 1.0 - np.clip((dims - low) / max(0.001, high - low), 0, 1)
print('YARN', round(low, 2), round(high, 2), round(mscale_rope, 4), round(kq_scale, 5), flush=True)

def rope(x, pos):
    ang = pos[:, None] * inv[None, :]
    t = freq_scale * ang * (1 - ramp[None, :]) + ang * ramp[None, :]
    c, s = np.cos(t) * mscale_rope, np.sin(t) * mscale_rope
    y = x.reshape(*x.shape[:-1], -1, 2)
    if x.ndim == 3:
        c, s = c[:, None, :], s[:, None, :]
    return np.stack([y[..., 0]*c - y[..., 1]*s, y[..., 0]*s + y[..., 1]*c], -1).reshape(x.shape)

ids = BPE(m).encode('The capital of France is')
print('IDS', ids, flush=True)
t0 = time.time()
dt, sh, _ = g.tensors['token_embd.weight']
x = np.stack([dequant(dt, g.raw_slice('token_embd.weight', i*hidden, hidden), (hidden,)).astype(np.float32) for i in ids])
for i in range(n_layer):
    t1 = time.time()
    h = rms(x, W(f'blk.{i}.attn_norm.weight'))
    q = (h @ W(f'blk.{i}.attn_q.weight').T).reshape(-1, n_head, key_len)
    qn, qr = q[..., :nope], q[..., nope:]
    kva = h @ W(f'blk.{i}.attn_kv_a_mqa.weight').T
    c = rms(kva[:, :kv_lora], W(f'blk.{i}.attn_kv_a_norm.weight'))
    kr = kva[:, kv_lora:]
    kvb = (c @ W(f'blk.{i}.attn_kv_b.weight').T).reshape(-1, n_head, nope + val_len)
    kn, v = kvb[..., :nope], kvb[..., nope:]
    pos = np.arange(len(x))
    k = np.concatenate([kn, np.broadcast_to(rope(kr, pos)[:, None, :], (len(x), n_head, rope_dim))], -1)
    q = np.concatenate([qn, rope(qr, pos)], -1)
    att = q @ k.transpose(0, 2, 1) * kq_scale
    mask = np.tril(np.ones(att.shape[1:], dtype=bool))
    att = np.where(mask, att, -1e9)
    att = np.exp(att - att.max(-1, keepdims=True)); att /= att.sum(-1, keepdims=True)
    y = (att @ v).reshape(len(x), n_head*val_len)
    x = x + y @ W(f'blk.{i}.attn_output.weight').T
    h = rms(x, W(f'blk.{i}.ffn_norm.weight'))
    if i < dense:
        gg = h @ W(f'blk.{i}.ffn_gate.weight').T
        uu = h @ W(f'blk.{i}.ffn_up.weight').T
        y = (gg / (1+np.exp(-gg)) * uu) @ W(f'blk.{i}.ffn_down.weight').T
    else:
        logits = h @ W(f'blk.{i}.ffn_gate_inp.weight').T
        probs = np.exp(logits - logits.max(-1, keepdims=True)); probs /= probs.sum(-1, keepdims=True)
        idx = np.argsort(-probs, axis=-1)[:, :topk]
        ww = np.take_along_axis(probs, idx, axis=-1); ww /= ww.sum(-1, keepdims=True)
        y = np.zeros_like(h)
        for r in range(len(h)):
            for e, wt in zip(idx[r], ww[r]):
                gg = h[r:r+1] @ sliceW(f'blk.{i}.ffn_gate_exps.weight', e).T
                uu = h[r:r+1] @ sliceW(f'blk.{i}.ffn_up_exps.weight', e).T
                act = gg / (1+np.exp(-gg)) * uu
                y[r:r+1] += (act @ sliceW(f'blk.{i}.ffn_down_exps.weight', e).T) * wt
        if n_shared:
            gg = h @ W(f'blk.{i}.ffn_gate_shexp.weight').T
            uu = h @ W(f'blk.{i}.ffn_up_shexp.weight').T
            y = y + (gg / (1+np.exp(-gg)) * uu) @ W(f'blk.{i}.ffn_down_shexp.weight').T
    x = x + y
    print('layer', i, round(time.time()-t1, 2), 's', flush=True)

x = rms(x, W('output_norm.weight'))
name = 'output.weight' if 'output.weight' in g.tensors else 'token_embd.weight'
last = x[-1]
out = []
for s in range(0, 102400, 4096):
    n = min(4096, 102400-s)
    dt, sh, _ = g.tensors[name]
    w = dequant(dt, g.raw_slice(name, s*hidden, n*hidden), (n, hidden)).astype(np.float32)
    out.append(last @ w.T)
logits = np.concatenate(out)
top = np.argsort(-logits)[:5]
toks = m['tokenizer.ggml.tokens']
print('TOP', [(int(t), toks[t] if t < len(toks) else '?', round(float(logits[t]), 2)) for t in top], flush=True)
print('TOTAL', round(time.time()-t0, 1), flush=True)
