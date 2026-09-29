"""The quantization plan: every integer format of integer TinyBERT, from one calibration pass.

A plan is a JSON document that fixes, for every tensor boundary, the integer width and the
power-of-two step (stored as an exponent: step = 2**exp), plus the per-channel folded constants
and the chosen design of every operation. The integer model (lutc/intref/model.py) and any
compiled implementation read only the plan and the FP32 weights; the weight-side integer
constants (INT8 weights, requant multipliers) are derived from them deterministically.

Calibration: one FP32 pass over SST-2 training sentences (live tokens only) records
  * every LayerNorm's input / output max -> 20-bit input step, 12-bit output step, folded gamma/beta
  * Q, K, V max per layer -> INT8 steps
  * every encoder Linear's per-input-channel max -> smoothing exponents and INT8 input step
  * GELU input / output max per layer -> 16-bit input / 12-bit output steps
  * pooler input / pre-tanh max
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from . import ops

SCHEMA = 1
LINEARS = {"query": "attention.self.query", "key": "attention.self.key", "value": "attention.self.value",
           "attn_out": "attention.output.dense", "ffn_up": "intermediate.dense", "ffn_down": "output.dense"}
DEFAULT_DESIGNS = {"softmax": "log", "layernorm": "lut8", "gelu": "rh8", "attention": "int8",
                   "linear": {"bits": 8, "smooth_alpha": 0.75}, "embeddings": {"bits": 8}}


def exp_of(max_abs: float, bits: int) -> int:
    """Step exponent of a signed `bits`-bit code covering [-R, R), R = the power of two above max_abs."""
    return math.ceil(math.log2(max(max_abs, 1e-12))) - (bits - 1)


def calibrate(model, batches) -> dict:
    """One FP32 pass; returns raw maxima (python floats / lists)."""
    import torch.nn.functional as F
    enc = model.bert.encoder.layer
    live = {}
    st = dict(ln_in=[0.0] * 9, ln_out=[0.0] * 9, q=[0.0] * 4, k=[0.0] * 4, v=[0.0] * 4,
              gelu_in=[0.0] * 4, gelu_out=[0.0] * 4, pool_in=0.0, pool_pre=0.0,
              lin_ch={f"{l}.{k}": None for l in range(4) for k in LINEARS})

    def mx(t):
        return float(t[live["m"]].abs().max())

    orig_ln = F.layer_norm
    cnt = [0]

    def ln_spy(x, shape, w=None, b=None, eps=1e-5):
        i = cnt[0] % 9
        cnt[0] += 1
        y = orig_ln(x, shape, w, b, eps)
        st["ln_in"][i] = max(st["ln_in"][i], mx(x))
        st["ln_out"][i] = max(st["ln_out"][i], mx(y))
        return y

    hooks = []
    for l, layer in enumerate(enc):
        for key, name in (("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value")):
            mod = layer.get_submodule(name)
            hooks.append(mod.register_forward_hook(lambda m, i, o, key=key, l=l: st[key].__setitem__(l, max(st[key][l], mx(o)))))
        hooks.append(layer.intermediate.dense.register_forward_hook(
            lambda m, i, o, l=l: st["gelu_in"].__setitem__(l, max(st["gelu_in"][l], mx(o)))))
        hooks.append(layer.intermediate.register_forward_hook(
            lambda m, i, o, l=l: st["gelu_out"].__setitem__(l, max(st["gelu_out"][l], mx(o)))))
        for k, name in LINEARS.items():
            def pre(m, inputs, key=f"{l}.{k}"):
                c = inputs[0][live["m"]].abs().amax(0)
                cur = st["lin_ch"][key]
                st["lin_ch"][key] = c if cur is None else torch.maximum(cur, c)
            hooks.append(layer.get_submodule(name).register_forward_pre_hook(pre))

    def pool_pre_hook(m, inputs):
        st["pool_in"] = max(st["pool_in"], float(inputs[0].abs().max()))

    def pool_hook(m, i, o):
        st["pool_pre"] = max(st["pool_pre"], float(o.abs().max()))

    hooks.append(model.bert.pooler.dense.register_forward_pre_hook(pool_pre_hook))
    hooks.append(model.bert.pooler.dense.register_forward_hook(pool_hook))
    torch.nn.functional.layer_norm = ln_spy
    try:
        with torch.inference_mode():
            for bt in batches:
                live["m"] = bt["attention_mask"].bool()
                cnt[0] = 0
                model(**{k: v for k, v in bt.items() if k != "labels"})
    finally:
        torch.nn.functional.layer_norm = orig_ln
        for h in hooks:
            h.remove()
    st["lin_ch"] = {k: v.tolist() for k, v in st["lin_ch"].items()}
    return st


def build(model, batches, designs: dict | None = None, meta: dict | None = None) -> dict:
    designs = {**DEFAULT_DESIGNS, **(designs or {})}
    st = calibrate(model, batches)
    alpha = designs["linear"]["smooth_alpha"]
    bits = designs["linear"]["bits"]
    lns = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]

    ln = []
    for i in range(9):
        ex = exp_of(st["ln_in"][i], ops.LN_XB)
        ys_exp = exp_of(st["ln_out"][i], ops.LN_OUT)
        ys = 2.0 ** ys_exp
        A = [g / ys for g in lns[i].weight.detach().double().tolist()]
        ga = math.ceil(math.log2(max(abs(a) for a in A))) - (ops.LN_AW - 1)
        ln.append(dict(in_exp=ex, out_exp=ys_exp, ga=ga, Aq=[round(a / 2 ** ga) for a in A],
                       B=[round(b / ys) for b in lns[i].bias.detach().double().tolist()]))

    layers = []
    for l, layer in enumerate(model.bert.encoder.layer):
        lin = {}
        for k, name in LINEARS.items():
            cm = torch.tensor(st["lin_ch"][f"{l}.{k}"], dtype=torch.float64).clamp(min=1e-6)
            wm = layer.get_submodule(name).weight.detach().double().abs().amax(0).clamp(min=1e-6)
            sm = torch.round(torch.log2(cm ** alpha / wm ** (1 - alpha))).to(torch.int64)
            lin[k] = dict(in_exp=exp_of(float((cm / torch.exp2(sm.double())).max()), bits), smooth=sm.tolist())
        layers.append(dict(q_exp=exp_of(st["q"][l], 8), k_exp=exp_of(st["k"][l], 8), v_exp=exp_of(st["v"][l], 8),
                           gelu_in_exp=exp_of(st["gelu_in"][l], ops.G_XB), gelu_out_exp=exp_of(st["gelu_out"][l], ops.G_YB),
                           linears=lin))

    emb = model.bert.embeddings
    eb = designs["embeddings"]["bits"]
    embeddings = dict(bits=eb, word_exp=exp_of(float(emb.word_embeddings.weight.abs().max()), eb),
                      pos_exp=exp_of(float(emb.position_embeddings.weight.abs().max()), eb),
                      type_exp=exp_of(float(emb.token_type_embeddings.weight.abs().max()), eb))
    return dict(schema=SCHEMA, meta=meta or {}, designs=designs,
                constants=dict(softmax=dict(TF=ops.SM_TF, EF=ops.SM_EF, tmul_bits=ops.SM_TMUL_BITS),
                               layernorm=dict(D=ops.LN_D, MB=ops.LN_MB, RB=ops.LN_RB, NZ=ops.LN_NZ, Z=ops.LN_Z,
                                              in_bits=ops.LN_XB, out_bits=ops.LN_OUT, AW=ops.LN_AW),
                               gelu=dict(in_bits=ops.G_XB, out_bits=ops.G_YB, IR=ops.G_IR),
                               requant=dict(mantissa_bits=ops.REQ_MB)),
                embeddings=embeddings, layernorm=ln, layers=layers,
                pooler=dict(in_exp=exp_of(st["pool_in"], 8), pre_exp=exp_of(st["pool_pre"], 12), out_exp=-7),
                classifier=dict(logit_exp=-10))


def save(plan: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")


def load(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    if plan.get("schema") != SCHEMA:
        raise ValueError(f"unsupported plan schema {plan.get('schema')}")
    return plan
