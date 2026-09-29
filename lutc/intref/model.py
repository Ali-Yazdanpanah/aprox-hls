"""Fully integer TinyBERT: the golden reference that compiled implementations must match bit-for-bit.

`IntTinyBert(plan, hf_model)` derives every integer constant from the plan and the FP32 weights
(INT8 weights with smoothing folded in, per-channel requant multipliers, shift amounts, tables),
then `forward` runs the whole model on integer codes only:

  embeddings   three INT8 tables (one power-of-two step each), shifted to the LayerNorm-0 input step
               and added
  per layer    Q/K/V Linears (INT8 in, INT8 weights, requant to INT8 Q/K/V)
               QK^T (exact), softmax candidate A (U1.12 P), P.V (exact accumulators)
               attn-out Linear -> requant to the LayerNorm input step, + residual (shifted), LayerNorm
               FFN-up Linear -> requant to the 16-bit GELU input, GELU (12-bit out)
               FFN-down Linear -> requant, + residual, LayerNorm
               every Linear input is a per-channel round-shift of the producer's code (smoothing folded)
  pooler       token 0 -> INT8 -> Linear -> 12-bit pre-activation -> tanh table -> INT8
  classifier   INT8 Linear -> logit codes; argmax

Every rescale is either a power-of-two round-shift or a per-channel (M, B, sh) fixed-point requant
(ops.make_requant); all intermediate values are int64 codes.
"""

from __future__ import annotations

import math

import torch

from . import ops
from .plan import LINEARS


class Linear:
    """INT8 Linear with smoothing folded into the weights and a per-channel requant on the output."""

    def __init__(self, module, in_exp: int, smooth, out_exp: int, bits: int = 8):
        w = module.weight.detach().double()
        s = torch.exp2(torch.as_tensor(smooth, dtype=torch.float64)) if smooth is not None else torch.ones(w.shape[1], dtype=torch.float64)
        ws = w * s[None, :]
        qmax = (1 << (bits - 1)) - 1
        sw = ws.abs().amax(dim=1).clamp(min=1e-12) / qmax
        self.w = torch.round(ws / sw[:, None]).clamp(-qmax, qmax).to(torch.int64)
        self.in_exp = in_exp
        self.smooth = torch.as_tensor(smooth, dtype=torch.int64) if smooth is not None else torch.zeros(w.shape[1], dtype=torch.int64)
        bias = module.bias.detach().double() if module.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
        self.M, self.B, self.sh = ops.make_requant(sw * 2.0 ** in_exp, bias, out_exp)
        self.bits = bits

    def input_from(self, code: torch.Tensor, src_exp) -> torch.Tensor:
        """Per-channel round-shift of a producer's code to this Linear's INT8 input (smoothing folded)."""
        return ops.clamp_bits(ops.round_shift(code, self.in_exp + self.smooth - src_exp), self.bits)

    def __call__(self, x8: torch.Tensor) -> torch.Tensor:
        return ops.requant(ops.int_matmul(x8, self.w), self.M, self.B, self.sh)


class IntTinyBert:
    def __init__(self, plan: dict, hf_model):
        d = plan["designs"]
        if (d["softmax"], d["layernorm"], d["gelu"], d["attention"]) != ("log", "lut8", "rh8", "int8"):
            raise ValueError(f"designs not implemented by the reference: {d}")
        self.plan = plan
        cfg = hf_model.config
        self.heads, self.dh = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
        bert = hf_model.bert
        e = plan["embeddings"]
        ln = plan["layernorm"]

        def table(w, exp):
            return ops.clamp_bits(torch.round(w.detach().double() / 2.0 ** exp).to(torch.int64), e["bits"])

        self.word = table(bert.embeddings.word_embeddings.weight, e["word_exp"])
        self.pos = table(bert.embeddings.position_embeddings.weight, e["pos_exp"])
        self.typ = table(bert.embeddings.token_type_embeddings.weight, e["type_exp"])
        self.emb_shift = (ln[0]["in_exp"] - e["word_exp"], ln[0]["in_exp"] - e["pos_exp"], ln[0]["in_exp"] - e["type_exp"])
        self.ln = [dict(Aq=torch.tensor(c["Aq"], dtype=torch.int64), B=torch.tensor(c["B"], dtype=torch.int64),
                        ga=c["ga"], in_exp=c["in_exp"], out_exp=c["out_exp"]) for c in ln]

        self.layers = []
        for l, (layer, lp) in enumerate(zip(bert.encoder.layer, plan["layers"])):
            a, f = 1 + 2 * l, 2 + 2 * l
            outs = dict(query=lp["q_exp"], key=lp["k_exp"], value=lp["v_exp"], attn_out=ln[a]["in_exp"],
                        ffn_up=lp["gelu_in_exp"], ffn_down=ln[f]["in_exp"])
            lin = {k: Linear(layer.get_submodule(name), lp["linears"][k]["in_exp"], lp["linears"][k]["smooth"], outs[k])
                   for k, name in LINEARS.items()}
            c = 2.0 ** (lp["q_exp"] + lp["k_exp"]) / math.sqrt(self.dh) * math.log2(math.e) * (1 << ops.SM_TF)
            self.layers.append(dict(lin=lin, lp=lp, ln_prev=2 * l, ln_a=a, ln_f=f,
                                    mt=round(c * (1 << ops.SM_TMUL_BITS)),
                                    fi=-lp["gelu_in_exp"], fo=-lp["gelu_out_exp"]))

        pp, cp = plan["pooler"], plan["classifier"]
        self.pooler = Linear(bert.pooler.dense, pp["in_exp"], None, pp["pre_exp"])
        codes = torch.arange(-(1 << 11), 1 << 11, dtype=torch.float64)
        self.tanh = ops.clamp_bits(torch.round(torch.tanh(codes * 2.0 ** pp["pre_exp"]) / 2.0 ** pp["out_exp"]).to(torch.int64), 8)
        self.classifier = Linear(hf_model.classifier, pp["out_exp"], None, cp["logit_exp"])

    def _layernorm(self, i, q):
        c = self.ln[i]
        return ops.layernorm_lut8(ops.clamp_bits(q, ops.LN_XB), c["Aq"], c["B"], c["ga"])

    def forward(self, input_ids, attention_mask, token_type_ids=None, trace: dict | None = None):
        def keep(name, v):
            if trace is not None:
                trace[name] = v
            return v

        b, n = input_ids.shape
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        pos = torch.arange(n)[None, :].expand(b, n)
        s0, s1, s2 = self.emb_shift
        x = (ops.round_shift(self.word[input_ids], s0) + ops.round_shift(self.pos[pos], s1)
             + ops.round_shift(self.typ[token_type_ids], s2))
        h = keep("ln0", self._layernorm(0, keep("emb", x)))
        live = attention_mask.bool()[:, None, None, :]
        H, dh = self.heads, self.dh
        for l, L in enumerate(self.layers):
            lin, lp = L["lin"], L["lp"]
            e_prev = self.ln[L["ln_prev"]]["out_exp"]

            def heads(t):
                return t.view(b, n, H, dh).transpose(1, 2)

            q = heads(ops.clamp_bits(lin["query"](lin["query"].input_from(h, e_prev)), 8))
            k = heads(ops.clamp_bits(lin["key"](lin["key"].input_from(h, e_prev)), 8))
            v = heads(ops.clamp_bits(lin["value"](lin["value"].input_from(h, e_prev)), 8))
            s = torch.round(torch.matmul(q.double(), k.double().transpose(-1, -2))).to(torch.int64)
            p = keep(f"l{l}.p", ops.softmax_log(ops.softmax_t(s, live, L["mt"]), live))
            ctx = torch.round(torch.matmul(p.double(), v.double())).to(torch.int64)
            ctx = ctx.transpose(1, 2).reshape(b, n, H * dh)
            ctx_exp = lp["v_exp"] - ops.SM_EF
            a = self.ln[L["ln_a"]]
            x = lin["attn_out"](lin["attn_out"].input_from(ctx, ctx_exp)) + ops.round_shift(h, a["in_exp"] - e_prev)
            h1 = keep(f"l{l}.ln_a", self._layernorm(L["ln_a"], x))
            g_in = ops.clamp_bits(lin["ffn_up"](lin["ffn_up"].input_from(h1, a["out_exp"])), ops.G_XB)
            g = keep(f"l{l}.gelu", ops.gelu_rh8(g_in, L["fi"], L["fo"]))
            f = self.ln[L["ln_f"]]
            x = lin["ffn_down"](lin["ffn_down"].input_from(g, -L["fo"])) + ops.round_shift(h1, f["in_exp"] - a["out_exp"])
            h = keep(f"l{l}.ln_f", self._layernorm(L["ln_f"], x))
        e_last = self.ln[-1]["out_exp"]
        pre = ops.clamp_bits(self.pooler(self.pooler.input_from(h[:, 0], e_last)), 12)
        pooled = self.tanh[pre + (1 << 11)]
        return keep("logits", self.classifier(pooled))

    def predict(self, batch) -> list[int]:
        with torch.no_grad():
            logits = self.forward(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
        return logits.argmax(-1).tolist()
