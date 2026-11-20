"""Compare GGUF-based layer-0 intermediates to HF ground truth."""
import sys
sys.path.insert(0, "scripts")
from ref_qwen3 import read_gguf, tensor, rms
import numpy as np

path = "Qwen3-0.6B-BF16.gguf"
d, off, meta, infos = read_gguf(path)
a = meta["general.architecture"]
dim = meta[a + ".embedding_length"]
heads = meta[a + ".attention.head_count"]
kvh = meta[a + ".attention.head_count_kv"]
hd = meta[a + ".attention.key_length"]
eps = meta[a + ".attention.layer_norm_rms_epsilon"]
p = "blk.0."

# HF ground truth (first 8 values each)
hf = {
    "embed": [-0.00244140625, 0.0164794921875, -0.044189453125, 0.0152587890625, 0.0067138671875, 0.0078125, -0.0022430419921875, 0.0247802734375],
    "attn_norm": [-0.014538636431097984, 0.5111533999443054, -1.143468976020813, 0.486364483833313, 0.05954042449593544, 0.21822598576545715, -0.02921324595808983, 1.0743738412857056],
    "q": [0.12236819416284561, 0.04172886162996292, 0.059646788984537125, -0.06336170434951782, 0.1177757978439331, 0.04032919555902481, -0.1528281569480896, 0.08176003396511078],
    "q_norm": [3.378211259841919, 0.31580856442451477, -0.2668733298778534, -0.6574664115905762, 1.8611629009246826, 0.38199958205223083, -1.0184077024459839, 0.727734386920929],
    "k": [0.15025709569454193, 0.062432825565338135, -0.029333237558603287, -0.03065643459558487, -0.03656908869743347, 0.21319518983364105, -0.10040736198425293, -0.0975533127784729],
    "k_norm": [0.4576912522315979, 0.341396301984787, -0.30357685685157776, -0.1451345682144165, -0.1509823501110077, 1.2675117254257202, -1.009661078453064, -0.5513435006141663],
    "v": [0.07542947679758072, -0.0021080970764160156, 0.028478160500526428, 0.0861048698425293, -0.050884366035461426, 0.02747116982936859, 0.011562041938304901, -0.0014991238713264465],
    "o_out": [0.31568455696105957, -0.2523036003112793, -0.06808219850063324, -0.13785749673843384, 0.13014185428619385, 0.17498499155044556, 0.02972550503909588, -1.3492414951324463],
    "ffn_norm": [0.7809721827507019, -0.0010018479079008102, 0.8800577521324158, -0.4880511164665222, 0.36507663130760193, 0.9752619862556458, 0.07444015890359879, -4.53872013092041],
    "gate": [1.034014344215393, -0.8077419400215149, 1.106595754623413, -0.9005528688430786, -1.140162706375122, -2.169149875640869, -0.866858959197998, 0.23489239811897278],
    "up": [-0.4518492519855499, -0.5060898065567017, -0.21851709485054016, -0.3405393660068512, 0.12293438613414764, 0.20574605464935303, 0.3522406220436096, -0.692570149898529],
    "down_in": [-0.3446640968322754, 0.12605932354927063, -0.18171881139278412, 0.08860934525728226, -0.03396069258451462, -0.04576979950070381, -0.09035351127386093, -0.09084909409284592],
    "out": [0.3119877874851227, -0.4505656063556671, -0.15495610237121582, -0.9972718358039856, 0.012038514018058777, 0.4897136688232422, -0.3669981360435486, -2.7158567905426025],
}


def show(name, arr):
    arr = np.asarray(arr).reshape(-1)[:8]
    tgt = np.array(hf[name], dtype=np.float32)
    d = np.abs(arr - tgt)
    print(f"{name:10s} maxdiff={d.max():.5g} cos={float(np.dot(arr,tgt)/(np.linalg.norm(arr)*np.linalg.norm(tgt))):.5f} ours={arr[:4].tolist()} hf={tgt[:4].tolist()}")


T = lambda n: tensor(d, off, infos, n)
x = T("token_embd.weight")[785].astype(np.float32)
show("embed", x)
xn = rms(x, T(p + "attn_norm.weight"), eps)
show("attn_norm", xn)
q = (xn @ T(p + "attn_q.weight").T).reshape(heads, hd)
show("q", q)
v = (xn @ T(p + "attn_v.weight").T).reshape(kvh, hd)
show("v", v)
k = (xn @ T(p + "attn_k.weight").T).reshape(kvh, hd)
show("k", k)
qn, kn = T(p + "attn_q_norm.weight"), T(p + "attn_k_norm.weight")
q = np.stack([rms(h, qn, eps) for h in q])
show("q_norm", q)
k = np.stack([rms(h, kn, eps) for h in k])
show("k_norm", k)
# single token: attention output = V replicated per head
attn = np.repeat(v, heads // kvh, axis=0).reshape(-1)
o = attn @ T(p + "attn_output.weight").T
show("o_out", o)
x2 = x + o
xn2 = rms(x2, T(p + "ffn_norm.weight"), eps)
show("ffn_norm", xn2)
g = xn2 @ T(p + "ffn_gate.weight").T
show("gate", g)
u = xn2 @ T(p + "ffn_up.weight").T
show("up", u)
di = (g / (1 + np.exp(-g))) * u
show("down_in", di)
dout = di @ T(p + "ffn_down.weight").T
show("out", x2 + dout)
