"""Assembles the hand-designed toy TinyBERT hw/comb module from:
  - fixed, hand-written primitive/composite module text (the actual design)
  - the LUT mux-tree leaves, built by render_lut.py (lutc/lut.py's own
    algorithm, reused verbatim -- see that file's docstring)
  - the per-layer weight/gamma/beta CONSTANTS computed by tinybert_toy_spec.py,
    substituted into an otherwise fixed module skeleton (a parameterized
    module instantiated with different constants, not a code generator that
    designs anything)
No linalg-to-fpga / fpga-to-hw passes are used anywhere in this file.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_lut import render_lut_module
import golden_spec as T

OUT = []
def emit(s): OUT.append(s.rstrip() + "\n")

emit("""// TinyBERT, toy dimensions, hand-written directly in the hw/comb dialects.
// No linalg, no fpga dialect, no conversion passes: every hw.module below was
// authored for this exercise. See the design note at the end of this file.
//
// Shapes: seq=2, hidden=2, heads=2 (head_dim=1), ffn=4, layers=4, vocab=4,
// max_pos=2, token_types=2. All activations are signed i4 (-8..7). Matmul
// accumulators and LUT arithmetic are i16 for headroom. Weights are baked in
// as hw.constant (a "baked" design, in this project's own vocabulary).
""")

# ---------------------------------------------------------------- primitives
emit("""
// ---- primitives -------------------------------------------------------

hw.module @mac(in %x : i4, in %w : i4, in %acc : i16, out y : i16) {
  %xs = comb.extract %x from 3 : (i4) -> i1
  %x16 = comb.concat %xsr, %x : i12, i4
  %xsr = comb.replicate %xs : (i1) -> i12
  %ws = comb.extract %w from 3 : (i4) -> i1
  %w16 = comb.concat %wsr, %w : i12, i4
  %wsr = comb.replicate %ws : (i1) -> i12
  %p = comb.mul %x16, %w16 : i16
  %y = comb.add %p, %acc : i16
  hw.output %y : i16
}

hw.module @clamp4(in %v : i16, out y : i4) {
  %c7 = hw.constant 7 : i16
  %cm8 = hw.constant -8 : i16
  %gt = comb.icmp sgt %v, %c7 : i16
  %v1 = comb.mux %gt, %c7, %v : i16
  %lt = comb.icmp slt %v1, %cm8 : i16
  %v2 = comb.mux %lt, %cm8, %v1 : i16
  %y = comb.extract %v2 from 0 : (i16) -> i4
  hw.output %y : i4
}

hw.module @shr1(in %x : i16, out y : i16) {
  %hi = comb.extract %x from 1 : (i16) -> i15
  %s = comb.extract %x from 15 : (i16) -> i1
  %y = comb.concat %s, %hi : i1, i15
  hw.output %y : i16
}
hw.module @shr2(in %x : i16, out y : i16) {
  %hi = comb.extract %x from 2 : (i16) -> i14
  %s = comb.extract %x from 15 : (i16) -> i1
  %sr = comb.replicate %s : (i1) -> i2
  %y = comb.concat %sr, %hi : i2, i14
  hw.output %y : i16
}
hw.module @shr4(in %x : i16, out y : i16) {
  %hi = comb.extract %x from 4 : (i16) -> i12
  %s = comb.extract %x from 15 : (i16) -> i1
  %sr = comb.replicate %s : (i1) -> i4
  %y = comb.concat %sr, %hi : i4, i12
  hw.output %y : i16
}
hw.module @shr8(in %x : i16, out y : i16) {
  %hi = comb.extract %x from 8 : (i16) -> i8
  %s = comb.extract %x from 15 : (i16) -> i1
  %sr = comb.replicate %s : (i1) -> i8
  %y = comb.concat %sr, %hi : i8, i8
  hw.output %y : i16
}

// after a matmul accumulate + bias: >>2, then saturate to i4.
hw.module @requant2(in %acc : i16, out y : i4) {
  %s = hw.instance "s" @shr2(x: %acc: i16) -> (y: i16)
  %y = hw.instance "c" @clamp4(v: %s: i16) -> (y: i4)
  hw.output %y : i4
}

// residual add: sign-extend both i4 operands, add, saturate (shift=0).
hw.module @clampAdd(in %a : i4, in %b : i4, out y : i4) {
  %as = comb.extract %a from 3 : (i4) -> i1
  %a16 = comb.concat %asr, %a : i12, i4
  %asr = comb.replicate %as : (i1) -> i12
  %bs = comb.extract %b from 3 : (i4) -> i1
  %b16 = comb.concat %bsr, %b : i12, i4
  %bsr = comb.replicate %bs : (i1) -> i12
  %sum = comb.add %a16, %b16 : i16
  %y = hw.instance "c" @clamp4(v: %sum: i16) -> (y: i4)
  hw.output %y : i4
}

// softmax's exp-domain distance: max(d, -15), d already i16 and <= 0.
hw.module @clampLow15(in %d : i16, out y : i16) {
  %lo = hw.constant -15 : i16
  %lt = comb.icmp slt %d, %lo : i16
  %y = comb.mux %lt, %lo, %d : i16
  hw.output %y : i16
}

// layernorm's variance: clamp above at 63 (the rsqrt table's domain).
hw.module @clampHigh63(in %v : i16, out y : i16) {
  %hi = hw.constant 63 : i16
  %gt = comb.icmp sgt %v, %hi : i16
  %y = comb.mux %gt, %hi, %v : i16
  hw.output %y : i16
}
""")

# ---------------------------------------------------------------- LUTs
emit("// ---- lookup tables (balanced comb.mux tree over hw.constant leaves,\n"
     "// exactly lutc/lut.py's construction, reused for these tables) --------\n")
emit(render_lut_module("exp16",   4, 5, tuple(T.EXP16)))
emit(render_lut_module("recip16", 4, 8, tuple(T.RECIP16)))
emit(render_lut_module("gelu16",  4, 4, tuple(T.GELU16)))
emit(render_lut_module("rsqrt64", 6, 8, tuple(T.RSQRT64)))

# ---------------------------------------------------------------- dot products
emit("""
// ---- dot products ------------------------------------------------------

hw.module @dot2(in %a0 : i4, in %a1 : i4, in %b0 : i4, in %b1 : i4, out y : i16) {
  %z = hw.constant 0 : i16
  %m0 = hw.instance "m0" @mac(x: %a0: i4, w: %b0: i4, acc: %z: i16) -> (y: i16)
  %y = hw.instance "m1" @mac(x: %a1: i4, w: %b1: i4, acc: %m0: i16) -> (y: i16)
  hw.output %y : i16
}

hw.module @dot4(in %a0 : i4, in %a1 : i4, in %a2 : i4, in %a3 : i4,
                 in %b0 : i4, in %b1 : i4, in %b2 : i4, in %b3 : i4, out y : i16) {
  %z = hw.constant 0 : i16
  %m0 = hw.instance "m0" @mac(x: %a0: i4, w: %b0: i4, acc: %z: i16) -> (y: i16)
  %m1 = hw.instance "m1" @mac(x: %a1: i4, w: %b1: i4, acc: %m0: i16) -> (y: i16)
  %m2 = hw.instance "m2" @mac(x: %a2: i4, w: %b2: i4, acc: %m1: i16) -> (y: i16)
  %y = hw.instance "m3" @mac(x: %a3: i4, w: %b3: i4, acc: %m2: i16) -> (y: i16)
  hw.output %y : i16
}
""")

# ---------------------------------------------------------------- softmax / context
emit("""
// ---- softmax over 2 scores, and one attention-head's context -----------
// One shared module: no baked weights, so every layer/head/row/position
// instances the SAME hardware (unlike the linear/layernorm modules below).

hw.module @softmax2row(in %s0 : i16, in %s1 : i16, in %keep0 : i1, in %keep1 : i1,
                        out p0 : i4, out p1 : i4) {
  %neg = hw.constant -30000 : i16
  %m0 = comb.mux %keep0, %s0, %neg : i16
  %m1 = comb.mux %keep1, %s1, %neg : i16
  %gt = comb.icmp slt %m0, %m1 : i16
  %mx = comb.mux %gt, %m1, %m0 : i16
  %d0raw = comb.sub %m0, %mx : i16
  %d1raw = comb.sub %m1, %mx : i16
  %d0 = hw.instance "c0" @clampLow15(d: %d0raw: i16) -> (y: i16)
  %d1 = hw.instance "c1" @clampLow15(d: %d1raw: i16) -> (y: i16)
  %fifteen = hw.constant 15 : i16
  %a0_16 = comb.add %d0, %fifteen : i16
  %a1_16 = comb.add %d1, %fifteen : i16
  %addr0 = comb.extract %a0_16 from 0 : (i16) -> i4
  %addr1 = comb.extract %a1_16 from 0 : (i16) -> i4
  %e0 = hw.instance "e0" @exp16(addr: %addr0: i4) -> (y: i5)
  %e1 = hw.instance "e1" @exp16(addr: %addr1: i4) -> (y: i5)
  %e0s = comb.extract %e0 from 4 : (i5) -> i1
  %e0_16 = comb.concat %e0sr, %e0 : i11, i5
  %e0sr = comb.replicate %e0s : (i1) -> i11
  %e1s = comb.extract %e1 from 4 : (i5) -> i1
  %e1_16 = comb.concat %e1sr, %e1 : i11, i5
  %e1sr = comb.replicate %e1s : (i1) -> i11
  %sum16 = comb.add %e0_16, %e1_16 : i16
  %negfifteen = hw.constant -15 : i16
  %r_16 = comb.add %sum16, %negfifteen : i16
  %raddr = comb.extract %r_16 from 0 : (i16) -> i4
  %r = hw.instance "r" @recip16(addr: %raddr: i4) -> (y: i8)
  %rs = comb.extract %r from 7 : (i8) -> i1
  %r_16b = comb.concat %rsr, %r : i8, i8
  %rsr = comb.replicate %rs : (i1) -> i8
  %prod = comb.mul %e0_16, %r_16b : i16
  %shifted = hw.instance "sh" @shr8(x: %prod: i16) -> (y: i16)
  %p0 = hw.instance "c2" @clamp4(v: %shifted: i16) -> (y: i4)
  %seven = hw.constant 7 : i4
  %p1 = comb.sub %seven, %p0 : i4
  hw.output %p0, %p1 : i4, i4
}

hw.module @ctxHead(in %p0 : i4, in %p1 : i4, in %v0 : i4, in %v1 : i4, out y : i4) {
  %acc = hw.instance "d" @dot2(a0: %p0: i4, a1: %p1: i4, b0: %v0: i4, b1: %v1: i4) -> (y: i16)
  %y = hw.instance "r" @requant2(acc: %acc: i16) -> (y: i4)
  hw.output %y : i4
}
""")

def linear2x2_module(name, W, b, kin, kout, dotname):
    """x is a 2-row batch, each row width kin; W: [kout][kin]; b: [kout]."""
    ins = ", ".join(f"in %x0_{i} : i4" for i in range(kin)) + ", " + \
          ", ".join(f"in %x1_{i} : i4" for i in range(kin))
    outs = ", ".join(f"out y0_{j} : i4" for j in range(kout)) + ", " + \
           ", ".join(f"out y1_{j} : i4" for j in range(kout))
    lines = [f"hw.module @{name}({ins}, {outs}) {{"]
    for j in range(kout):
        w_args = ", ".join(f"b{i}: %w{j}_{i}: i4" for i in range(kin))
        w_consts = "\n".join(f"  %w{j}_{i} = hw.constant {W[j][i]} : i4" for i in range(kin))
        bconst = f"  %bias{j} = hw.constant {b[j]} : i16"
        lines.append(w_consts); lines.append(bconst)
        for row in (0, 1):
            a_args = ", ".join(f"a{i}: %x{row}_{i}: i4" for i in range(kin))
            lines.append(f"  %acc{row}_{j} = hw.instance \"dot{row}_{j}\" @{dotname}({a_args}, {w_args}) -> (y: i16)")
            lines.append(f"  %acc{row}_{j}b = comb.add %acc{row}_{j}, %bias{j} : i16")
            lines.append(f"  %y{row}_{j} = hw.instance \"rq{row}_{j}\" @requant2(acc: %acc{row}_{j}b: i16) -> (y: i4)")
    outvals = ", ".join(f"%y0_{j}" for j in range(kout)) + ", " + \
              ", ".join(f"%y1_{j}" for j in range(kout))
    outtys = ", ".join("i4" for _ in range(2 * kout))
    lines.append(f"  hw.output {outvals} : {outtys}")
    lines.append("}")
    return "\n".join(lines) + "\n"

def layernorm_module(name, gamma, beta):
    lines = [f"""hw.module @{name}(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {{
  %x0s = comb.extract %x0 from 3 : (i4) -> i1
  %x0_16 = comb.concat %x0sr, %x0 : i12, i4
  %x0sr = comb.replicate %x0s : (i1) -> i12
  %x1s = comb.extract %x1 from 3 : (i4) -> i1
  %x1_16 = comb.concat %x1sr, %x1 : i12, i4
  %x1sr = comb.replicate %x1s : (i1) -> i12
  %sum = comb.add %x0_16, %x1_16 : i16
  %mean = hw.instance "m" @shr1(x: %sum: i16) -> (y: i16)
  %c0 = comb.sub %x0_16, %mean : i16
  %c1 = comb.sub %x1_16, %mean : i16
  %sq0 = comb.mul %c0, %c0 : i16
  %sq1 = comb.mul %c1, %c1 : i16
  %varsum = comb.add %sq0, %sq1 : i16
  %var = hw.instance "v" @shr1(x: %varsum: i16) -> (y: i16)
  %varc = hw.instance "vc" @clampHigh63(v: %var: i16) -> (y: i16)
  %vaddr = comb.extract %varc from 0 : (i16) -> i6
  %rq = hw.instance "rq" @rsqrt64(addr: %vaddr: i6) -> (y: i8)
  %rqs = comb.extract %rq from 7 : (i8) -> i1
  %rq_16 = comb.concat %rqsr, %rq : i8, i8
  %rqsr = comb.replicate %rqs : (i1) -> i8
  %sc0 = comb.mul %c0, %rq_16 : i16
  %sc1 = comb.mul %c1, %rq_16 : i16
  %sc0s = hw.instance "s0" @shr4(x: %sc0: i16) -> (y: i16)
  %sc1s = hw.instance "s1" @shr4(x: %sc1: i16) -> (y: i16)
  %g0 = hw.constant {gamma[0]} : i16
  %g1 = hw.constant {gamma[1]} : i16
  %be0 = hw.constant {beta[0]} : i16
  %be1 = hw.constant {beta[1]} : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}}
"""]
    return lines[0]

# ---- embeddings: tiny mux trees over hw.constant, hand-written (2/4 entries) --
def small_table_module(name, id_bits, table_pairs):
    """table_pairs: list of (h0,h1) rows, len == 2**id_bits. Emits ONE module,
    two independent mux trees sharing the extracted id bits."""
    n = 1 << id_bits
    assert len(table_pairs) == n
    lines = [f"hw.module @{name}(in %id : i{id_bits}, out h0 : i4, out h1 : i4) {{"]
    bit = []
    for b in range(id_bits):
        bn = f"%bit{b}"
        lines.append(f"  {bn} = comb.extract %id from {b} : (i{id_bits}) -> i1")
        bit.append(bn)
    for col in range(2):
        nodes = []
        for i in range(n):
            vn = f"%{name}_c{col}_v{i}"
            lines.append(f"  {vn} = hw.constant {table_pairs[i][col]} : i4")
            nodes.append(vn)
        for b in range(id_bits):
            nxt = []
            for i in range(0, len(nodes), 2):
                mn = f"%{name}_c{col}_m{b}_{i}"
                lines.append(f"  {mn} = comb.mux {bit[b]}, {nodes[i+1]}, {nodes[i]} : i4")
                nxt.append(mn)
            nodes = nxt
        lines.append(f"  %h{col} = {nodes[0].replace('%','%')}" if False else "")
    # fix output naming: rename final nodes to h0/h1 by re-emitting with target names
    return lines

def small_table_module2(name, id_bits, table_pairs):
    n = 1 << id_bits
    lines = [f"hw.module @{name}(in %id : i{id_bits}, out h0 : i4, out h1 : i4) {{"]
    bit = []
    for b in range(id_bits):
        bn = f"%bit{b}"
        lines.append(f"  {bn} = comb.extract %id from {b} : (i{id_bits}) -> i1")
        bit.append(bn)
    outs = []
    for col in range(2):
        nodes = []
        for i in range(n):
            vn = f"%{name}_c{col}_v{i}"
            lines.append(f"  {vn} = hw.constant {table_pairs[i][col]} : i4")
            nodes.append(vn)
        for b in range(id_bits):
            nxt = []
            for i in range(0, len(nodes), 2):
                mn = f"%{name}_c{col}_m{b}_{i}"
                lines.append(f"  {mn} = comb.mux {bit[b]}, {nodes[i+1]}, {nodes[i]} : i4")
                nxt.append(mn)
            nodes = nxt
        outs.append(nodes[0])
    lines.append(f"  hw.output {outs[0]}, {outs[1]} : i4, i4")
    lines.append("}")
    return "\n".join(lines) + "\n"

emit("// ---- embedding tables (tiny mux trees, hand-written) -------------------\n")
emit(small_table_module2("word_emb", 2, T.word_emb))
emit(small_table_module2("pos_emb", 1, T.pos_emb))
emit(small_table_module2("type_emb", 1, T.type_emb))
emit("""
hw.module @embedRow(in %word_id : i2, in %pos_id : i1, in %type_id : i1, out h0 : i4, out h1 : i4) {
  %w0, %w1 = hw.instance "w" @word_emb(id: %word_id: i2) -> (h0: i4, h1: i4)
  %p0, %p1 = hw.instance "p" @pos_emb(id: %pos_id: i1) -> (h0: i4, h1: i4)
  %t0, %t1 = hw.instance "t" @type_emb(id: %type_id: i1) -> (h0: i4, h1: i4)
  %s0 = hw.instance "a0" @clampAdd(a: %w0: i4, b: %p0: i4) -> (y: i4)
  %h0 = hw.instance "a0b" @clampAdd(a: %s0: i4, b: %t0: i4) -> (y: i4)
  %s1 = hw.instance "a1" @clampAdd(a: %w1: i4, b: %p1: i4) -> (y: i4)
  %h1 = hw.instance "a1b" @clampAdd(a: %s1: i4, b: %t1: i4) -> (y: i4)
  hw.output %h0, %h1 : i4, i4
}
""")

# ---- per-layer weight-baked modules -------------------------------------
for li, spec in enumerate(T.layers):
    emit(f"// ---- layer {li} -----------------------------------------------------\n")
    emit(linear2x2_module(f"l{li}_q", spec["Wq"]["W"], spec["Wq"]["b"], 2, 2, "dot2"))
    emit(linear2x2_module(f"l{li}_k", spec["Wk"]["W"], spec["Wk"]["b"], 2, 2, "dot2"))
    emit(linear2x2_module(f"l{li}_v", spec["Wv"]["W"], spec["Wv"]["b"], 2, 2, "dot2"))
    emit(linear2x2_module(f"l{li}_o", spec["Wo"]["W"], spec["Wo"]["b"], 2, 2, "dot2"))
    emit(linear2x2_module(f"l{li}_up", spec["Wup"]["W"], spec["Wup"]["b"], 2, 4, "dot2"))
    emit(linear2x2_module(f"l{li}_dn", spec["Wdn"]["W"], spec["Wdn"]["b"], 4, 2, "dot4"))
    emit(layernorm_module(f"l{li}_ln1", spec["g1"], spec["b1"]))
    emit(layernorm_module(f"l{li}_ln2", spec["g2"], spec["b2"]))

def gelu_apply(name_prefix, xvar):
    """x is i4; returns (lines, out_name) applying the gelu16 LUT via x+(-8) address trick."""
    lines = [
      f"  %{name_prefix}_addr = comb.add {xvar}, %negeight : i4",
      f"  %{name_prefix}_g = hw.instance \"{name_prefix}\" @gelu16(addr: %{name_prefix}_addr: i4) -> (y: i4)",
    ]
    return lines, f"%{name_prefix}_g"

def layer_module(li):
    p = f"l{li}"
    lines = [f"""hw.module @{p}(in %x00 : i4, in %x01 : i4, in %x10 : i4, in %x11 : i4,
                 in %keep0 : i1, in %keep1 : i1, out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {{"""]
    lines.append("  %negeight = hw.constant -8 : i4")
    # Q,K,V (whole 2x2 batch each -> 4 outputs)
    lines.append(f"  %q00,%q01,%q10,%q11 = hw.instance \"q\" @{p}_q(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)")
    lines.append(f"  %k00,%k01,%k10,%k11 = hw.instance \"k\" @{p}_k(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)")
    lines.append(f"  %v00,%v01,%v10,%v11 = hw.instance \"v\" @{p}_v(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)")
    # head_dim=1: head h's q/k/v at position i are the h-th column of Q/K/V row i.
    # scores[i][j] per head = q_h[i]*k_h[j] (a bare MAC with acc=0); softmax per
    # (row i, head h) over j in {0,1}; context[i][h] = sum_j p_j * v_h[j].
    # linear2x2's outputs are named y{row}_{col}, destructured here as q{row}{col}
    # (col == head, since head_dim=1): q00=row0/head0, q01=row0/head1, etc.
    qcol = {(r, h): f"q{r}{h}" for r in (0, 1) for h in (0, 1)}   # (row,head)
    kcol = {(r, h): f"k{r}{h}" for r in (0, 1) for h in (0, 1)}
    vcol = {(r, h): f"v{r}{h}" for r in (0, 1) for h in (0, 1)}
    ctx = {}
    for h in range(2):
        for i in range(2):
            z = f"z_{h}_{i}"
            lines.append(f"  %{z} = hw.constant 0 : i16")
            for j in range(2):
                lines.append(f"  %s{h}_{i}_{j} = hw.instance \"s{h}{i}{j}\" @mac(x: %{qcol[(i,h)]}: i4, w: %{kcol[(j,h)]}: i4, acc: %{z}: i16) -> (y: i16)")
            lines.append(f"  %p{h}_{i}_0,%p{h}_{i}_1 = hw.instance \"sm{h}{i}\" @softmax2row(s0: %s{h}_{i}_0: i16, s1: %s{h}_{i}_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)")
            lines.append(f"  %ctx{h}_{i} = hw.instance \"ch{h}{i}\" @ctxHead(p0: %p{h}_{i}_0: i4, p1: %p{h}_{i}_1: i4, v0: %{vcol[(0,h)]}: i4, v1: %{vcol[(1,h)]}: i4) -> (y: i4)")
            ctx[(i,h)] = f"%ctx{h}_{i}"
    # merge heads (pure wiring: head_dim=1) -> attn context rows, then Wo.
    lines.append(f"  %ao00,%ao01,%ao10,%ao11 = hw.instance \"o\" @{p}_o(x0_0: {ctx[(0,0)]}: i4, x0_1: {ctx[(0,1)]}: i4, x1_0: {ctx[(1,0)]}: i4, x1_1: {ctx[(1,1)]}: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)")
    # residual 1 + LN1
    lines.append("  %r100 = hw.instance \"ra00\" @clampAdd(a: %x00: i4, b: %ao00: i4) -> (y: i4)")
    lines.append("  %r101 = hw.instance \"ra01\" @clampAdd(a: %x01: i4, b: %ao01: i4) -> (y: i4)")
    lines.append("  %r110 = hw.instance \"ra10\" @clampAdd(a: %x10: i4, b: %ao10: i4) -> (y: i4)")
    lines.append("  %r111 = hw.instance \"ra11\" @clampAdd(a: %x11: i4, b: %ao11: i4) -> (y: i4)")
    lines.append(f"  %n100,%n101 = hw.instance \"ln1a\" @{p}_ln1(x0: %r100: i4, x1: %r101: i4) -> (y0: i4, y1: i4)")
    lines.append(f"  %n110,%n111 = hw.instance \"ln1b\" @{p}_ln1(x0: %r110: i4, x1: %r111: i4) -> (y0: i4, y1: i4)")
    # FFN: up (2x2->2x4), gelu elementwise, down (2x4->2x2)
    lines.append(f"  %u00,%u01,%u02,%u03,%u10,%u11,%u12,%u13 = hw.instance \"up\" @{p}_up(x0_0: %n100: i4, x0_1: %n101: i4, x1_0: %n110: i4, x1_1: %n111: i4) -> (y0_0: i4, y0_1: i4, y0_2: i4, y0_3: i4, y1_0: i4, y1_1: i4, y1_2: i4, y1_3: i4)")
    for row, cols in ((0, "0123"), (1, "0123")):
        for c in cols:
            gl, gname = gelu_apply(f"{p}_g{row}{c}", f"%u{row}{c}")
            lines.extend(gl)
    lines.append(f"  %d00,%d01,%d10,%d11 = hw.instance \"dn\" @{p}_dn("
                  f"x0_0: %{p}_g00_g: i4, x0_1: %{p}_g01_g: i4, x0_2: %{p}_g02_g: i4, x0_3: %{p}_g03_g: i4, "
                  f"x1_0: %{p}_g10_g: i4, x1_1: %{p}_g11_g: i4, x1_2: %{p}_g12_g: i4, x1_3: %{p}_g13_g: i4"
                  f") -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)")
    lines.append("  %r200 = hw.instance \"rb00\" @clampAdd(a: %n100: i4, b: %d00: i4) -> (y: i4)")
    lines.append("  %r201 = hw.instance \"rb01\" @clampAdd(a: %n101: i4, b: %d01: i4) -> (y: i4)")
    lines.append("  %r210 = hw.instance \"rb10\" @clampAdd(a: %n110: i4, b: %d10: i4) -> (y: i4)")
    lines.append("  %r211 = hw.instance \"rb11\" @clampAdd(a: %n111: i4, b: %d11: i4) -> (y: i4)")
    lines.append(f"  %y00,%y01 = hw.instance \"ln2a\" @{p}_ln2(x0: %r200: i4, x1: %r201: i4) -> (y0: i4, y1: i4)")
    lines.append(f"  %y10,%y11 = hw.instance \"ln2b\" @{p}_ln2(x0: %r210: i4, x1: %r211: i4) -> (y0: i4, y1: i4)")
    lines.append("  hw.output %y00, %y01, %y10, %y11 : i4, i4, i4, i4")
    lines.append("}")
    return "\n".join(lines) + "\n"

for li in range(4):
    emit(layer_module(li))

emit(f"""
// ---- top: embeddings, 4 stacked layers ---------------------------------
hw.module @tinybert_toy(in %word_id0 : i2, in %word_id1 : i2,
                        in %type_id0 : i1, in %type_id1 : i1,
                        in %keep0 : i1, in %keep1 : i1,
                        out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {{
  %pos0 = hw.constant 0 : i1
  %pos1 = hw.constant 1 : i1
  %e00,%e01 = hw.instance "emb0" @embedRow(word_id: %word_id0: i2, pos_id: %pos0: i1, type_id: %type_id0: i1) -> (h0: i4, h1: i4)
  %e10,%e11 = hw.instance "emb1" @embedRow(word_id: %word_id1: i2, pos_id: %pos1: i1, type_id: %type_id1: i1) -> (h0: i4, h1: i4)
  %x1_00,%x1_01,%x1_10,%x1_11 = hw.instance "layer0" @l0(x00: %e00: i4, x01: %e01: i4, x10: %e10: i4, x11: %e11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  %x2_00,%x2_01,%x2_10,%x2_11 = hw.instance "layer1" @l1(x00: %x1_00: i4, x01: %x1_01: i4, x10: %x1_10: i4, x11: %x1_11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  %x3_00,%x3_01,%x3_10,%x3_11 = hw.instance "layer2" @l2(x00: %x2_00: i4, x01: %x2_01: i4, x10: %x2_10: i4, x11: %x2_11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  %x4_00,%x4_01,%x4_10,%x4_11 = hw.instance "layer3" @l3(x00: %x3_00: i4, x01: %x3_01: i4, x10: %x3_10: i4, x11: %x3_11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  hw.output %x4_00, %x4_01, %x4_10, %x4_11 : i4, i4, i4, i4
}}
""")

if __name__ == "__main__":
    out_path = HERE / "tinybert_toy.mlir"
    out_path.write_text("".join(OUT))
    print(f"wrote {out_path}:", sum(len(s.splitlines()) for s in OUT), "lines")
