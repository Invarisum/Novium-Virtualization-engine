"""Tiny GGUF transformer runner: CuPy scalar CUDA-core kernels + cuBLAS attention."""
from __future__ import annotations

import os
import re
from pathlib import Path

try:
    import cupy as cp
except ImportError:
    cp = None
import numpy as np

from .gguf import GGUF
try:
    from .kernels import Kernels
except ImportError:
    Kernels = None


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}, {chr(c): b for b, c in zip(bs, cs)}


class Tokenizer:
    def __init__(self, meta):
        self.b2u, self.u2b = _bytes_to_unicode()
        self.tokens = list(meta.get("tokenizer.ggml.tokens", []))
        self.scores = list(meta.get("tokenizer.ggml.scores", []))
        merges = meta.get("tokenizer.ggml.merges", [])
        self.ranks = {}
        for i, m in enumerate(merges):
            parts = m.split(" ") if isinstance(m, str) else m
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = i
        self.lookup = {t: i for i, t in enumerate(self.tokens)}
        self.byte_tokens = {}
        for i, t in enumerate(self.tokens):
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", t)
            if m:
                self.byte_tokens[int(m.group(1), 16)] = i

    def _bpe(self, pieces):
        out = []
        for w in pieces:
            syms = []
            for b in w.encode("utf-8"):
                syms.append(self.b2u[b])
            while len(syms) > 1:
                best, bi = None, -1
                for i in range(len(syms) - 1):
                    r = self.ranks.get((syms[i], syms[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, bi = r, i
                if bi < 0:
                    break
                syms[bi : bi + 2] = [syms[bi] + syms[bi + 1]]
            out.extend(syms)
        return out

    def encode(self, text: str):
        pieces = re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\w\s]|\s+", text)
        syms = self._bpe(pieces)
        return [self.lookup[s] for s in syms if s in self.lookup]

    def decode(self, ids):
        text = "".join(self.tokens[i] for i in ids if 0 <= i < len(self.tokens))
        raw = bytearray()
        i = 0
        while i < len(text):
            if text[i] in self.u2b:
                raw.append(self.u2b[text[i]])
                i += 1
                continue
            if text[i] == "<" and i + 5 < len(text) and text[i + 4] == ">":
                try:
                    raw.append(int(text[i + 1 : i + 4], 16))
                    i += 5
                    continue
                except ValueError:
                    pass
            raw.extend(text[i].encode("utf-8"))
            i += 1
        return raw.decode("utf-8", "replace")


class Model:
    def __init__(self, path: str, max_ctx: int = 512):
        self.g = GGUF(path)
        self.meta = self.g.meta
        self.arch = self.meta.get("general.architecture", "llama")
        p = self.arch + "."
        m = self.meta
        self.dim = int(m.get(p + "embedding_length", 0))
        self.n_layers = int(m.get(p + "block_count", 0))
        self.n_heads = int(m.get(p + "attention.head_count", 0))
        self.n_kv = int(m.get(p + "attention.head_count_kv", self.n_heads))
        self.head_dim = int(m.get(p + "attention.key_length", self.dim // max(self.n_heads, 1)))
        self.ffn = int(m.get(p + "feed_forward_length", 0))
        self.experts = int(m.get(p + "expert_count", 0))
        self.active = int(m.get(p + "expert_used_count", 0)) or self.experts
        self.eps = float(m.get(p + "attention.layer_norm_rms_epsilon", 1e-5))
        self.theta = float(m.get(p + "rope.freq_base", 10000.0))
        self.vocab = len(self.tokens) if hasattr(self, "tokens") else int(m.get(p + "vocab_size", 0))
        self.max_ctx = max_ctx
        self.tok = Tokenizer(m)
        self.vocab = len(self.tok.tokens)
        if Kernels is None:
            raise RuntimeError("cupy is required for GPU inference")
        self.k = Kernels()
        self.w = {}
        self._load_weights()
        self.kv_k = cp.zeros((self.n_layers, max_ctx, self.n_kv, self.head_dim), dtype=cp.float32)
        self.kv_v = cp.zeros((self.n_layers, max_ctx, self.n_kv, self.head_dim), dtype=cp.float32)

    def _mat(self, name):
        arr = self.g.tensor(name)
        d = self.g.tensors[name].dims
        if len(d) == 2:
            arr = arr.reshape(int(d[1]), int(d[0]))
        return cp.asarray(arr.astype(np.float16))

    def _vec(self, name):
        return cp.asarray(self.g.tensor(name).astype(np.float32))

    def _load_weights(self):
        for i in range(self.n_layers):
            b = f"blk.{i}."
            for role in ["attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                         "attn_q_norm", "attn_k_norm"]:
                n = b + role + ".weight"
                if n in self.g.tensors:
                    self.w[n] = self._vec(n) if "norm" in role else self._mat(n)
            if self.experts:
                for role in ["ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
                             "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"]:
                    n = b + role + ".weight"
                    if n in self.g.tensors:
                        self.w[n] = self._vec(n) if role == "ffn_gate_inp" else self._mat(n)
            else:
                for role in ["ffn_gate", "ffn_up", "ffn_down"]:
                    n = b + role + ".weight"
                    if n in self.g.tensors:
                        self.w[n] = self._mat(n)
        for role in ["output_norm", "final_norm"]:
            n = role + ".weight"
            if n in self.g.tensors:
                self.w[n] = self._vec(n)
        self.head_w = self._mat("output.weight" if "output.weight" in self.g.tensors else "token_embd.weight")
        self.embed = self.g.tensor("token_embd.weight").reshape(self.vocab, self.dim)

    def _rope(self, vec, pos, heads):
        half = self.head_dim // 2
        v = vec.reshape(heads, self.head_dim)
        i = cp.arange(half, dtype=cp.float32)
        a = pos * cp.power(float(self.theta), -2.0 * i / self.head_dim)
        c = cp.cos(a)
        s = cp.sin(a)
        v0 = v[:, :half].copy()
        v1 = v[:, half:].copy()
        v[:, :half] = v0 * c - v1 * s
        v[:, half:] = v0 * s + v1 * c

    def step(self, token: int, pos: int) -> int:
        k = self.k
        buf = cp.empty(self.dim, dtype=cp.float32)
        x = cp.asarray(self.embed[token].astype(np.float32))
        xn = cp.empty_like(x)
        q = cp.empty(self.n_heads * self.head_dim, dtype=cp.float32)
        kv = cp.empty(self.n_kv * self.head_dim, dtype=cp.float32)
        vv = cp.empty_like(kv)
        attn = cp.empty_like(q)
        proj = cp.empty_like(x)
        gate = cp.empty(self.ffn, dtype=cp.float32)
        up = cp.empty_like(gate)
        hid = cp.empty_like(gate)
        down = cp.empty(self.dim, dtype=cp.float32)
        for l in range(self.n_layers):
            b = f"blk.{l}."
            k.rms(x, self.w[b + "attn_norm.weight"], xn, self.eps)
            k.matvec(self.w[b + "attn_q.weight"], xn, q, self.n_heads * self.head_dim, self.dim)
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] q0", float(cp.max(cp.abs(q))), "xn", float(cp.max(cp.abs(xn))), flush=True)
            k.matvec(self.w[b + "attn_k.weight"], xn, kv, self.n_kv * self.head_dim, self.dim)
            k.matvec(self.w[b + "attn_v.weight"], xn, vv, self.n_kv * self.head_dim, self.dim)
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] raw kv nan", int(cp.isnan(kv).sum()), "raw vv nan", int(cp.isnan(vv).sum()), flush=True)
            for role, vec, heads in [("attn_q_norm", q, self.n_heads), ("attn_k_norm", kv, self.n_kv)]:
                n = b + role + ".weight"
                if n in self.w:
                    w = self.w[n]
                    v = vec.reshape(heads, self.head_dim)
                    ss = cp.sum(v * v, axis=1, keepdims=True)
                    wv = w.reshape(heads, self.head_dim) if w.size == heads * self.head_dim else w[None, :]
                    v *= 1.0 / cp.sqrt(ss / self.head_dim + self.eps) * wv
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] stage", "before-rope", "qnan", int(cp.isnan(q).sum()), "knan", int(cp.isnan(kv).sum()), flush=True)
            self._rope(q, pos, self.n_heads)
            self._rope(kv, pos, self.n_kv)
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] kv nan", int(cp.isnan(kv).sum()), "vv nan", int(cp.isnan(vv).sum()), flush=True)
            self.kv_k[l, pos] = kv.reshape(self.n_kv, self.head_dim)
            self.kv_v[l, pos] = vv.reshape(self.n_kv, self.head_dim)
            qh = q.reshape(self.n_heads, self.head_dim)
            kh = self.kv_k[l, : pos + 1].transpose(1, 0, 2)
            vh = self.kv_v[l, : pos + 1].transpose(1, 0, 2)
            group = self.n_heads // self.n_kv
            qg = qh.reshape(self.n_kv, group, self.head_dim)
            scores = cp.matmul(qg, kh.transpose(0, 2, 1)) / np.sqrt(self.head_dim)
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] scores nan", int(cp.isnan(scores).sum()), "max", float(cp.max(scores)), flush=True)
            probs = cp.exp(scores - cp.max(scores, axis=-1, keepdims=True))
            probs /= cp.sum(probs, axis=-1, keepdims=True)
            out = cp.matmul(probs, vh).reshape(self.n_heads, self.head_dim)
            attn[:] = out.reshape(-1)
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] stage", "attn", "nan", int(cp.isnan(attn).sum()), "max", float(cp.max(cp.abs(attn))), flush=True)
            k.matvec(self.w[b + "attn_output.weight"], attn, proj, self.dim, self.n_heads * self.head_dim)
            k.add(x, proj, buf)
            x, buf = buf, x
            if os.environ.get("NVE_DEBUG") and l == 0:
                print("[dbg] stage", "post-attn-x", "nan", int(cp.isnan(x).sum()), "max", float(cp.max(cp.abs(x))), flush=True)
            k.rms(x, self.w[b + "ffn_norm.weight"], xn, self.eps)
            if self.experts:
                self._moe(b, xn, buf, gate, up, hid, down)
            else:
                k.matvec(self.w[b + "ffn_gate.weight"], xn, gate, self.ffn, self.dim)
                k.matvec(self.w[b + "ffn_up.weight"], xn, up, self.ffn, self.dim)
                k.silu_mul(gate, up, hid)
                if os.environ.get("NVE_DEBUG") and l == 0:
                    print("[dbg] stage", "hidden", "nan", int(cp.isnan(hid).sum()), "max", float(cp.max(cp.abs(hid))), flush=True)
                k.matvec(self.w[b + "ffn_down.weight"], hid, proj, self.dim, self.ffn)
                k.add(x, proj, buf)
            x, buf = buf, x
        nname = "output_norm.weight" if "output_norm.weight" in self.w else "final_norm.weight"
        k.rms(x, self.w[nname], xn, self.eps)
        logits = cp.empty(self.vocab, dtype=cp.float32)
        k.matvec(self.head_w, xn, logits, self.vocab, self.dim)
        if os.environ.get("NVE_DEBUG"):
            ref = cp.matmul(self.head_w, xn)
            print("[dbg] head matvec diff", float(cp.max(cp.abs(logits - ref))), flush=True)
            top = cp.argsort(logits)[-5:][::-1]
            print("[dbg] logits max", float(cp.max(logits)), "min", float(cp.min(logits)),
                  "nan", int(cp.isnan(logits).sum()), "top", top.get().tolist(), flush=True)
        return int(cp.argmax(logits))

    def _moe(self, b, xn, out, gate, up, hid, down):
        k = self.k
        router = cp.empty(self.experts, dtype=cp.float32)
        k.matvec(self.w[b + "ffn_gate_inp.weight"], xn, router, self.experts, self.dim)
        chosen = cp.argsort(router)[-self.active :]
        out[:] = 0
        for e in chosen:
            e = int(e)
            wg = self._expert(b + "ffn_gate_exps.weight", e)
            wu = self._expert(b + "ffn_up_exps.weight", e)
            wd = self._expert(b + "ffn_down_exps.weight", e)
            k.matvec(wg, xn, gate, self.ffn, self.dim)
            k.matvec(wu, xn, up, self.ffn, self.dim)
            k.silu_mul(gate, up, hid)
            k.matvec(wd, hid, down, self.dim, self.ffn)
            out += down * float(router[e]) / max(float(cp.sum(cp.exp(router - cp.max(router)))), 1e-9)
        k.add(out, cp.zeros_like(out), out)

    def _expert(self, name, e):
        w = self.w[name]
        d = self.g.tensors[name].dims
        n_exp = int(d[-1])
        rows = w.shape[0] // n_exp
        return w[e * rows : (e + 1) * rows]

    def generate(self, tokens, n_new):
        out = []
        pos = 0
        nxt = 0
        for t in tokens:
            nxt = self.step(int(t), pos)
            pos += 1
        for _ in range(n_new):
            out.append(nxt)
            nxt = self.step(nxt, pos)
            pos += 1
        return out
