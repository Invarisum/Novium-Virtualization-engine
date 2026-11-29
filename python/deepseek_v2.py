"""Independent prototype of the DeepSeek-V2 (MoE + MLA) forward pass from GGUF.

Validates the math in Python before porting it to the Rust engine. Inputs are
token IDs so tokenization is not part of the experiment.

  python3 python/deepseek_v2.py --model file.gguf --token-ids 1,2,3 \
      --max-tokens 8 --device cuda:0
"""
import argparse
import struct
import numpy as np

# ---------------------------------------------------------------- GGUF reader

class GGUF:
    def __init__(self, path):
        self.f = open(path, 'rb')
        if self.f.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        self.version, self.tensor_count, self.kv_count = struct.unpack('<IQQ', self.f.read(20))
        self.meta = {}
        for _ in range(self.kv_count):
            k = self._str()
            self.meta[k] = self._val(struct.unpack('<I', self.f.read(4))[0])
        self.tensors = {}
        for _ in range(self.tensor_count):
            name = self._str()
            nd = struct.unpack('<I', self.f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, self.f.read(8 * nd))
            dtype = struct.unpack('<I', self.f.read(4))[0]
            off = struct.unpack('<Q', self.f.read(8))[0]
            # GGUF dims are ggml ne0..; reverse to row-major (out, in, ...).
            self.tensors[name] = (dtype, tuple(reversed(dims)), off)
        align = int(self.meta.get('general.alignment', 32))
        self.data_start = (self.f.tell() + align - 1) // align * align

    def _str(self):
        return self.f.read(struct.unpack('<Q', self.f.read(8))[0]).decode('utf-8')

    def _val(self, t):
        fmts = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i',
                6: '<f', 7: '?', 10: '<Q', 11: '<q', 12: '<d'}
        if t in fmts:
            return struct.unpack(fmts[t], self.f.read(struct.calcsize(fmts[t])))[0]
        if t == 8:
            return self._str()
        if t == 9:
            et = struct.unpack('<I', self.f.read(4))[0]
            n = struct.unpack('<Q', self.f.read(8))[0]
            if et == 8:
                return [self._str() for _ in range(n)]
            if et == 7:
                return np.frombuffer(self.f.read(n), dtype=np.bool_).copy()
            dt = {0: np.uint8, 4: np.uint32, 5: np.int32,
                  6: np.float32, 10: np.uint64, 11: np.int64}[et]
            return np.frombuffer(self.f.read(n * np.dtype(dt).itemsize), dtype=dt).copy()
        raise ValueError(f'unsupported metadata type {t}')

    def raw(self, name):
        dtype, shape, off = self.tensors[name]
        n = int(np.prod(shape))
        nbytes = int(np.ceil(n * BYTES_PER_ELEMENT[dtype]))
        self.f.seek(self.data_start + off)
        return np.frombuffer(self.f.read(nbytes), dtype=np.uint8).copy()

    def raw_slice(self, name, first, count):
        """Bytes for a contiguous element range (used to stream one expert)."""
        dtype, shape, off = self.tensors[name]
        per = BYTES_PER_ELEMENT[dtype]
        self.f.seek(self.data_start + off + int(first * per))
        return np.frombuffer(self.f.read(int(np.ceil(count * per))), dtype=np.uint8).copy()


# K-quants carry extra scale/min bytes, so bytes-per-element is not just
# bits-per-element divided by eight.
BYTES_PER_ELEMENT = {0:4, 1:2, 2:18/32, 3:20/32, 6:22/32, 7:24/32,
    8:34/32, 9:40/32, 10:84/256, 11:110/256, 12:144/256, 13:176/256,
    14:210/256, 15:32/256, 16:42/256, 17:42/256, 18:42/256, 19:42/256,
    20:18/32, 21:42/256, 22:42/256, 23:144/256, 24:1, 25:2, 26:4,
    27:8, 28:8, 29:42/256, 30:2}


# ---------------------------------------------------------------- dequantizers

def f16(x):
    u = np.asarray(x, dtype=np.uint16)
    s = ((u & 0x8000) >> 15).astype(np.float32)
    e = ((u & 0x7c00) >> 10).astype(np.int32)
    f = (u & 0x03ff).astype(np.float32)
    v = np.where(e == 0, f * 2.0**-24,
        np.where(e == 31, np.where(f == 0, np.inf, np.nan),
                 (f + 1024.0) * 2.0**(e - 25)))
    return np.where(s != 0, -v, v).astype(np.float32)


def dequant(dtype, raw, shape):
    n = int(np.prod(shape))
    if dtype == 0:
        return raw.view(np.float32).astype(np.float16).reshape(shape)
    if dtype == 1:
        return f16(raw.view(np.uint16)).astype(np.float16).reshape(shape)
    if dtype == 30:
        u = raw.view(np.uint16).astype(np.uint32)
        return ((u << 16).view(np.float32)).astype(np.float16).reshape(shape)
    if dtype == 6:  # Q5_0
        nb = n // 32
        b = raw.reshape(nb, 22)
        d = f16(b[:, 0:2].copy().view(np.uint16))[:, 0:1]
        qh = b[:, 2:6].copy().view(np.uint32).reshape(nb)
        qs = b[:, 6:22]
        out = np.empty((nb, 32), dtype=np.float32)
        for j in range(16):
            xh0 = ((qh >> j) << 4) & 0x10
            xh1 = (qh >> (j + 12)) & 0x10
            out[:, j] = d[:, 0] * (((qs[:, j] & 0x0F) | xh0).astype(np.int32) - 16)
            out[:, j+16] = d[:, 0] * (((qs[:, j] >> 4) | xh1).astype(np.int32) - 16)
        return np.clip(out, -65504, 65504).astype(np.float16).reshape(shape)
    if dtype == 8:  # Q8_0
        b = raw.reshape(n // 32, 34)
        d = f16(b[:, :2].copy().view(np.uint16))[:, 0:1]
        q = b[:, 2:].view(np.int8).reshape(n // 32, 32)
        return (d * q).astype(np.float16).reshape(shape)
    if dtype == 12:  # Q4_K
        b = raw.reshape(n // 256, 144)
        d = f16(b[:, 0:2].copy().view(np.uint16))[:, 0]
        mn = f16(b[:, 2:4].copy().view(np.uint16))[:, 0]
        sc = b[:, 4:16]
        q = b[:, 16:144].reshape(n // 256, 4, 32)
        out = np.empty((n // 256, 256), dtype=np.float32)
        for j in range(4):
            ds = sc[:, j] & 63
            ms = sc[:, j + 4] & 63
            d1, m1 = (d * ds)[:, None], (mn * ms)[:, None]
            out[:, j*64:j*64+32] = d1 * (q[:, j, :] & 0xF) - m1
            out[:, j*64+32:j*64+64] = d1 * (q[:, j, :] >> 4) - m1
        return np.clip(out, -65504, 65504).astype(np.float16).reshape(shape)
    if dtype == 14:  # Q6_K: 128 low bytes, 64 high bytes, 16 scales
        nb = n // 256
        b = raw.reshape(nb, 210)
        ql = b[:, 0:128].reshape(nb, 2, 64).astype(np.int16)
        qh = b[:, 128:192].reshape(nb, 2, 32).astype(np.int16)
        sc = b[:, 192:208].view(np.int8).reshape(nb, 2, 8)
        d = f16(b[:, 208:210].copy().view(np.uint16))[:, 0:1]
        out = np.empty((nb, 256), dtype=np.float32)
        l = np.arange(32)
        sub = l // 16
        for h in range(2):
            q1 = ((ql[:, h, :32] & 0xF) | (((qh[:, h] >> 0) & 3) << 4)) - 32
            q2 = ((ql[:, h, 32:] & 0xF) | (((qh[:, h] >> 2) & 3) << 4)) - 32
            q3 = ((ql[:, h, :32] >> 4) | (((qh[:, h] >> 4) & 3) << 4)) - 32
            q4 = ((ql[:, h, 32:] >> 4) | (((qh[:, h] >> 6) & 3) << 4)) - 32
            base = h * 128
            out[:, base + 0:base + 32]  = d * sc[:, h, sub + 0] * q1
            out[:, base + 32:base + 64] = d * sc[:, h, sub + 2] * q2
            out[:, base + 64:base + 96] = d * sc[:, h, sub + 4] * q3
            out[:, base + 96:base + 128] = d * sc[:, h, sub + 6] * q4
        return np.clip(out, -65504, 65504).astype(np.float16).reshape(shape)
    raise ValueError(f'unsupported quant dtype {dtype}')


# ---------------------------------------------------------------- tokenizer

def bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class BPE:
    """Minimal GGUF BPE tokenizer (byte fallback + ranked merges)."""

    def __init__(self, meta):
        self.tokens = list(meta['tokenizer.ggml.tokens'])
        self.id_of = {t: i for i, t in enumerate(self.tokens)}
        merges = meta.get('tokenizer.ggml.merges', [])
        self.rank = {}
        for i, m in enumerate(merges):
            if isinstance(m, bytes):
                m = m.decode('utf-8')
            a, _, b = m.partition(' ')
            self.rank[(a, b)] = i
        self.byte_char = bytes_to_unicode()
        self.byte_token = {}
        for i, t in enumerate(self.tokens):
            if t.startswith('<0x') and t.endswith('>') and len(t) == 6:
                try:
                    self.byte_token[int(t[3:5], 16)] = i
                except ValueError:
                    pass
        self.bos = int(meta.get('tokenizer.ggml.bos_token_id', -1))
        self.add_bos = bool(meta.get('tokenizer.ggml.add_bos_token', False))

    def encode(self, text):
        parts = []
        for b in text.encode('utf-8'):
            ch = chr(b)
            tid = self.id_of.get(ch)
            if tid is None:
                tid = self.id_of.get(self.byte_char[b])
            if tid is None:
                tid = self.byte_token.get(b)
            if tid is None:
                raise ValueError(f'no token for byte {b:#x}')
            parts.append(tid)
        while len(parts) >= 2:
            best, best_rank = None, None
            for j in range(len(parts) - 1):
                pair = (self.tokens[parts[j]], self.tokens[parts[j + 1]])
                r = self.rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = j, r
            if best is None:
                break
            a, b = parts[best], parts[best + 1]
            merged = self.id_of.get(self.tokens[a] + self.tokens[b])
            if merged is None:
                break
            parts[best:best + 2] = [merged]
        if self.add_bos and self.bos >= 0:
            parts.insert(0, self.bos)
        return parts


# ---------------------------------------------------------------- model

def rmsnorm(x, w, eps=1e-6):
    import torch
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype) * w


class DeepSeekV2:
    def __init__(self, path, device='cpu'):
        import torch
        self.torch = torch
        self.dev = torch.device(device)
        self.g = GGUF(path)
        m = self.g.meta
        arch = m.get('general.architecture', 'llama')
        kv = lambda name, default=None: m.get(f'{arch}.{name}', m.get(name, default))
        self.arch = arch
        self.n_layer = int(kv('block_count'))
        self.hidden = int(kv('embedding_length'))
        self.n_head = int(kv('attention.head_count'))
        self.q_lora = int(kv('attention.q_lora_rank', 0))
        self.kv_lora = int(kv('attention.kv_lora_rank', 0))
        self.n_exp = int(kv('expert_count', 0))
        self.topk = int(kv('expert_used_count', 0))
        self.n_shared = int(kv('expert_shared_count', 0))
        self.dense_layers = int(kv('leading_dense_block_count', 1))
        self.tokens = m.get('tokenizer.ggml.tokens', [])
        self.bpe = BPE(m) if 'tokenizer.ggml.tokens' in m else None
        sh = lambda n: self.g.tensors[n][1]
        self.rope_dim = int(kv('rope.dimension_count', sh('blk.0.attn_kv_a_mqa.weight')[0] - self.kv_lora))
        self.head_dim = int(kv('attention.key_length', sh('blk.0.attn_q.weight')[0] // self.n_head))
        self.vdim = int(kv('attention.value_length', self.hidden // self.n_head))
        self.nope = self.head_dim - self.rope_dim
        theta = float(kv('rope.freq_base', 10000.0))
        factor = float(kv('rope.scaling.factor', 1.0))
        freq = 1.0 / (theta ** (torch.arange(0, self.rope_dim, 2, device=self.dev, dtype=torch.float32) / self.rope_dim))
        self.inv_freq = freq / factor
        self.cache = {}

    def t(self, name):
        if name in self.cache:
            return self.cache[name]
        dtype, shape, _ = self.g.tensors[name]
        a = dequant(dtype, self.g.raw(name), shape)
        t = self.torch.from_numpy(a).to(self.dev)
        self.cache[name] = t
        return t

    def expert(self, name, e):
        """Dequantize one expert's slice only (no full 64-expert materialization)."""
        dtype, shape, _ = self.g.tensors[name]
        per = int(np.prod(shape[1:]))
        a = dequant(dtype, self.g.raw_slice(name, e * per, per), shape[1:])
        return self.torch.from_numpy(a).to(self.dev)

    def layer(self, i):
        for k in [k for k in self.cache if k.startswith('blk.') and not k.startswith(f'blk.{i}.')]:
            del self.cache[k]

    def rope(self, x, pos):
        t = self.torch
        ang = pos.float().unsqueeze(-1) * self.inv_freq
        for _ in range(x.ndim - 2):
            ang = ang.unsqueeze(1)
        c, s = ang.cos(), ang.sin()
        y = x.float().reshape(*x.shape[:-1], -1, 2)
        return t.stack([y[..., 0]*c - y[..., 1]*s, y[..., 0]*s + y[..., 1]*c], -1).flatten(-2).to(x.dtype)

    def attn(self, x, i, pos, past):
        t = self.torch
        h = rmsnorm(x, self.t(f'blk.{i}.attn_norm.weight'))
        q = (h @ self.t(f'blk.{i}.attn_q.weight').T).reshape(-1, self.n_head, self.head_dim)
        qn, qr = q[..., :self.nope], q[..., self.nope:]
        kva = h @ self.t(f'blk.{i}.attn_kv_a_mqa.weight').T
        c = rmsnorm(kva[:, :self.kv_lora], self.t(f'blk.{i}.attn_kv_a_norm.weight'))
        kr = kva[:, self.kv_lora:]
        kvb = (c @ self.t(f'blk.{i}.attn_kv_b.weight').T).reshape(-1, self.n_head, self.nope + self.vdim)
        kn, v = kvb[..., :self.nope], kvb[..., self.nope:]
        k = t.cat([kn, self.rope(kr, pos).unsqueeze(1).expand(-1, self.n_head, -1)], -1)
        q = t.cat([qn, self.rope(qr, pos)], -1)
        kc, vc = (t.cat([past[0], k], 1), t.cat([past[1], v], 1)) if past else (k, v)
        att = (q @ kc.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
        mask = t.ones(att.shape[-2], att.shape[-1], dtype=t.bool, device=self.dev).tril()
        att = att.masked_fill(~mask, float('-inf')).softmax(-1)
        y = (att @ vc).reshape(-1, self.n_head * self.vdim)
        return x + y @ self.t(f'blk.{i}.attn_output.weight').T, (kc, vc)

    def ff(self, x, i):
        t = self.torch
        if i <= 2:
            print(f'  FF {i} enter rss={self.rss()} gpu={t.cuda.memory_allocated()//2**20 if self.dev.type=="cuda" else 0}MiB', flush=True)
        h = rmsnorm(x, self.t(f'blk.{i}.ffn_norm.weight'))
        if i < self.dense_layers:
            g = h @ self.t(f'blk.{i}.ffn_gate.weight').T
            u = h @ self.t(f'blk.{i}.ffn_up.weight').T
            return x + (t.nn.functional.silu(g) * u) @ self.t(f'blk.{i}.ffn_down.weight').T
        probs = (h @ self.t(f'blk.{i}.ffn_gate_inp.weight').T).softmax(-1)
        vals, idx = probs.topk(self.topk, -1)
        w = vals / vals.sum(-1, keepdim=True)
        y = t.zeros_like(h)
        for r in range(h.shape[0]):
            for e, wt in zip(idx[r].tolist(), w[r].tolist()):
                g = h[r:r+1] @ self.expert(f'blk.{i}.ffn_gate_exps.weight', e).T
                u = h[r:r+1] @ self.expert(f'blk.{i}.ffn_up_exps.weight', e).T
                d = (t.nn.functional.silu(g) * u) @ self.expert(f'blk.{i}.ffn_down_exps.weight', e).T
                y[r:r+1] += d * wt
        if self.n_shared:
            g = h @ self.t(f'blk.{i}.ffn_gate_shexp.weight').T
            u = h @ self.t(f'blk.{i}.ffn_up_shexp.weight').T
            y = y + (t.nn.functional.silu(g) * u) @ self.t(f'blk.{i}.ffn_down_shexp.weight').T
        return x + y

    def rss(self):
        for line in open('/proc/self/status'):
            if line.startswith('VmRSS:'):
                return line.split()[1] + ' kB'
        return '?'

    def forward(self, ids, past=None):
        t = self.torch
        base = past[0][0].shape[1] if past else 0
        print(f'FWD base={base} rss={self.rss()} gpu={t.cuda.memory_allocated()//2**20 if self.dev.type=="cuda" else 0}MiB', flush=True)
        x = self.embed(ids)
        pos = t.arange(base, base + len(ids), device=self.dev)
        newkv = []
        for i in range(self.n_layer):
            self.layer(i)
            import gc
            gc.collect()
            if self.dev.type == 'cuda':
                t.cuda.empty_cache()
            if i <= 2 or i % 5 == 0:
                print(f'  layer {i} rss={self.rss()} gpu={t.cuda.memory_allocated()//2**20 if self.dev.type=="cuda" else 0}MiB', flush=True)
            x, kv = self.attn(x, i, pos, past[i] if past else None)
            newkv.append(kv)
            x = self.ff(x, i)
        x = rmsnorm(x, self.t('output_norm.weight'))
        return self.lm_head(x[:, -1, :]), newkv

    def embed(self, ids):
        t = self.torch
        name = 'token_embd.weight'
        dtype, shape, _ = self.g.tensors[name]
        rows = []
        for i in ids:
            raw = self.g.raw_slice(name, i * self.hidden, self.hidden)
            rows.append(t.from_numpy(dequant(dtype, raw, (self.hidden,))).to(self.dev))
        return t.stack(rows)

    def lm_head(self, x):
        t = self.torch
        name = 'output.weight' if 'output.weight' in self.g.tensors else 'token_embd.weight'
        dtype, shape, _ = self.g.tensors[name]
        vocab = shape[0]
        chunk = 4096
        out = []
        for s in range(0, vocab, chunk):
            n = min(chunk, vocab - s)
            raw = self.g.raw_slice(name, s * self.hidden, n * self.hidden)
            w = t.from_numpy(dequant(dtype, raw, (n, self.hidden))).to(self.dev)
            out.append(x @ w.T)
        return t.cat(out, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--token-ids', default='')
    ap.add_argument('--prompt', default='The capital of France is')
    ap.add_argument('--max-tokens', type=int, default=8)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    model = DeepSeekV2(a.model, a.device)
    if a.token_ids:
        ids = [int(x) for x in a.token_ids.split(',') if x]
    else:
        ids = model.bpe.encode(a.prompt)
    print('PROMPT_IDS', ','.join(map(str, ids)), flush=True)
    kv = None
    out = []
    for step in range(a.max_tokens):
        logits, kv = model.forward(ids, kv)
        nxt = int(logits.argmax(-1).item())
        out.append(nxt)
        print(f'step {step}: token={nxt} text={model.tokens[nxt] if nxt < len(model.tokens) else "?"}', flush=True)
        ids = [nxt]
    print('IDS', ','.join(map(str, out)))


if __name__ == '__main__':
    main()
