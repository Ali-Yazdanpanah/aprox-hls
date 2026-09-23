// TinyBERT, toy dimensions, hand-written directly in the hw/comb dialects.
// No linalg, no fpga dialect, no conversion passes: every hw.module below was
// authored for this exercise. See the design note at the end of this file.
//
// Shapes: seq=2, hidden=2, heads=2 (head_dim=1), ffn=4, layers=4, vocab=4,
// max_pos=2, token_types=2. All activations are signed i4 (-8..7). Matmul
// accumulators and LUT arithmetic are i16 for headroom. Weights are baked in
// as hw.constant (a "baked" design, in this project's own vocabulary).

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
// ---- lookup tables (balanced comb.mux tree over hw.constant leaves,
// exactly lutc/lut.py's construction, reused for these tables) --------
hw.module @exp16(in %addr : i4, out y : i5) {
  %exp16_v1 = hw.constant 0 : i5
  %exp16_v2 = hw.constant 0 : i5
  %exp16_v3 = hw.constant 1 : i5
  %exp16_v4 = hw.constant 1 : i5
  %exp16_v5 = hw.constant 1 : i5
  %exp16_v6 = hw.constant 1 : i5
  %exp16_v7 = hw.constant 2 : i5
  %exp16_v8 = hw.constant 2 : i5
  %exp16_v9 = hw.constant 3 : i5
  %exp16_v10 = hw.constant 3 : i5
  %exp16_v11 = hw.constant 4 : i5
  %exp16_v12 = hw.constant 6 : i5
  %exp16_v13 = hw.constant 7 : i5
  %exp16_v14 = hw.constant 9 : i5
  %exp16_v15 = hw.constant 12 : i5
  %exp16_v16 = hw.constant 15 : i5
  %exp16_v17 = comb.extract %addr from 0 : (i4) -> i1
  %exp16_v18 = comb.extract %addr from 1 : (i4) -> i1
  %exp16_v19 = comb.extract %addr from 2 : (i4) -> i1
  %exp16_v20 = comb.extract %addr from 3 : (i4) -> i1
  %exp16_v21 = comb.mux %exp16_v17, %exp16_v2, %exp16_v1 : i5
  %exp16_v22 = comb.mux %exp16_v17, %exp16_v4, %exp16_v3 : i5
  %exp16_v23 = comb.mux %exp16_v17, %exp16_v6, %exp16_v5 : i5
  %exp16_v24 = comb.mux %exp16_v17, %exp16_v8, %exp16_v7 : i5
  %exp16_v25 = comb.mux %exp16_v17, %exp16_v10, %exp16_v9 : i5
  %exp16_v26 = comb.mux %exp16_v17, %exp16_v12, %exp16_v11 : i5
  %exp16_v27 = comb.mux %exp16_v17, %exp16_v14, %exp16_v13 : i5
  %exp16_v28 = comb.mux %exp16_v17, %exp16_v16, %exp16_v15 : i5
  %exp16_v29 = comb.mux %exp16_v18, %exp16_v22, %exp16_v21 : i5
  %exp16_v30 = comb.mux %exp16_v18, %exp16_v24, %exp16_v23 : i5
  %exp16_v31 = comb.mux %exp16_v18, %exp16_v26, %exp16_v25 : i5
  %exp16_v32 = comb.mux %exp16_v18, %exp16_v28, %exp16_v27 : i5
  %exp16_v33 = comb.mux %exp16_v19, %exp16_v30, %exp16_v29 : i5
  %exp16_v34 = comb.mux %exp16_v19, %exp16_v32, %exp16_v31 : i5
  %exp16_v35 = comb.mux %exp16_v20, %exp16_v34, %exp16_v33 : i5
  hw.output %exp16_v35 : i5
}
hw.module @recip16(in %addr : i4, out y : i8) {
  %recip16_v1 = hw.constant 119 : i8
  %recip16_v2 = hw.constant 112 : i8
  %recip16_v3 = hw.constant 105 : i8
  %recip16_v4 = hw.constant 100 : i8
  %recip16_v5 = hw.constant 94 : i8
  %recip16_v6 = hw.constant 90 : i8
  %recip16_v7 = hw.constant 85 : i8
  %recip16_v8 = hw.constant 81 : i8
  %recip16_v9 = hw.constant 78 : i8
  %recip16_v10 = hw.constant 75 : i8
  %recip16_v11 = hw.constant 72 : i8
  %recip16_v12 = hw.constant 69 : i8
  %recip16_v13 = hw.constant 66 : i8
  %recip16_v14 = hw.constant 64 : i8
  %recip16_v15 = hw.constant 62 : i8
  %recip16_v16 = hw.constant 60 : i8
  %recip16_v17 = comb.extract %addr from 0 : (i4) -> i1
  %recip16_v18 = comb.extract %addr from 1 : (i4) -> i1
  %recip16_v19 = comb.extract %addr from 2 : (i4) -> i1
  %recip16_v20 = comb.extract %addr from 3 : (i4) -> i1
  %recip16_v21 = comb.mux %recip16_v17, %recip16_v2, %recip16_v1 : i8
  %recip16_v22 = comb.mux %recip16_v17, %recip16_v4, %recip16_v3 : i8
  %recip16_v23 = comb.mux %recip16_v17, %recip16_v6, %recip16_v5 : i8
  %recip16_v24 = comb.mux %recip16_v17, %recip16_v8, %recip16_v7 : i8
  %recip16_v25 = comb.mux %recip16_v17, %recip16_v10, %recip16_v9 : i8
  %recip16_v26 = comb.mux %recip16_v17, %recip16_v12, %recip16_v11 : i8
  %recip16_v27 = comb.mux %recip16_v17, %recip16_v14, %recip16_v13 : i8
  %recip16_v28 = comb.mux %recip16_v17, %recip16_v16, %recip16_v15 : i8
  %recip16_v29 = comb.mux %recip16_v18, %recip16_v22, %recip16_v21 : i8
  %recip16_v30 = comb.mux %recip16_v18, %recip16_v24, %recip16_v23 : i8
  %recip16_v31 = comb.mux %recip16_v18, %recip16_v26, %recip16_v25 : i8
  %recip16_v32 = comb.mux %recip16_v18, %recip16_v28, %recip16_v27 : i8
  %recip16_v33 = comb.mux %recip16_v19, %recip16_v30, %recip16_v29 : i8
  %recip16_v34 = comb.mux %recip16_v19, %recip16_v32, %recip16_v31 : i8
  %recip16_v35 = comb.mux %recip16_v20, %recip16_v34, %recip16_v33 : i8
  hw.output %recip16_v35 : i8
}
hw.module @gelu16(in %addr : i4, out y : i4) {
  %gelu16_v1 = hw.constant 0 : i4
  %gelu16_v2 = hw.constant 0 : i4
  %gelu16_v3 = hw.constant 0 : i4
  %gelu16_v4 = hw.constant -1 : i4
  %gelu16_v5 = hw.constant -1 : i4
  %gelu16_v6 = hw.constant -1 : i4
  %gelu16_v7 = hw.constant -1 : i4
  %gelu16_v8 = hw.constant 0 : i4
  %gelu16_v9 = hw.constant 0 : i4
  %gelu16_v10 = hw.constant 1 : i4
  %gelu16_v11 = hw.constant 1 : i4
  %gelu16_v12 = hw.constant 2 : i4
  %gelu16_v13 = hw.constant 3 : i4
  %gelu16_v14 = hw.constant 4 : i4
  %gelu16_v15 = hw.constant 6 : i4
  %gelu16_v16 = hw.constant 7 : i4
  %gelu16_v17 = comb.extract %addr from 0 : (i4) -> i1
  %gelu16_v18 = comb.extract %addr from 1 : (i4) -> i1
  %gelu16_v19 = comb.extract %addr from 2 : (i4) -> i1
  %gelu16_v20 = comb.extract %addr from 3 : (i4) -> i1
  %gelu16_v21 = comb.mux %gelu16_v17, %gelu16_v2, %gelu16_v1 : i4
  %gelu16_v22 = comb.mux %gelu16_v17, %gelu16_v4, %gelu16_v3 : i4
  %gelu16_v23 = comb.mux %gelu16_v17, %gelu16_v6, %gelu16_v5 : i4
  %gelu16_v24 = comb.mux %gelu16_v17, %gelu16_v8, %gelu16_v7 : i4
  %gelu16_v25 = comb.mux %gelu16_v17, %gelu16_v10, %gelu16_v9 : i4
  %gelu16_v26 = comb.mux %gelu16_v17, %gelu16_v12, %gelu16_v11 : i4
  %gelu16_v27 = comb.mux %gelu16_v17, %gelu16_v14, %gelu16_v13 : i4
  %gelu16_v28 = comb.mux %gelu16_v17, %gelu16_v16, %gelu16_v15 : i4
  %gelu16_v29 = comb.mux %gelu16_v18, %gelu16_v22, %gelu16_v21 : i4
  %gelu16_v30 = comb.mux %gelu16_v18, %gelu16_v24, %gelu16_v23 : i4
  %gelu16_v31 = comb.mux %gelu16_v18, %gelu16_v26, %gelu16_v25 : i4
  %gelu16_v32 = comb.mux %gelu16_v18, %gelu16_v28, %gelu16_v27 : i4
  %gelu16_v33 = comb.mux %gelu16_v19, %gelu16_v30, %gelu16_v29 : i4
  %gelu16_v34 = comb.mux %gelu16_v19, %gelu16_v32, %gelu16_v31 : i4
  %gelu16_v35 = comb.mux %gelu16_v20, %gelu16_v34, %gelu16_v33 : i4
  hw.output %gelu16_v35 : i4
}
hw.module @rsqrt64(in %addr : i6, out y : i8) {
  %rsqrt64_v1 = hw.constant 32 : i8
  %rsqrt64_v2 = hw.constant 14 : i8
  %rsqrt64_v3 = hw.constant 11 : i8
  %rsqrt64_v4 = hw.constant 9 : i8
  %rsqrt64_v5 = hw.constant 8 : i8
  %rsqrt64_v6 = hw.constant 7 : i8
  %rsqrt64_v7 = hw.constant 6 : i8
  %rsqrt64_v8 = hw.constant 6 : i8
  %rsqrt64_v9 = hw.constant 6 : i8
  %rsqrt64_v10 = hw.constant 5 : i8
  %rsqrt64_v11 = hw.constant 5 : i8
  %rsqrt64_v12 = hw.constant 5 : i8
  %rsqrt64_v13 = hw.constant 5 : i8
  %rsqrt64_v14 = hw.constant 4 : i8
  %rsqrt64_v15 = hw.constant 4 : i8
  %rsqrt64_v16 = hw.constant 4 : i8
  %rsqrt64_v17 = hw.constant 4 : i8
  %rsqrt64_v18 = hw.constant 4 : i8
  %rsqrt64_v19 = hw.constant 4 : i8
  %rsqrt64_v20 = hw.constant 4 : i8
  %rsqrt64_v21 = hw.constant 4 : i8
  %rsqrt64_v22 = hw.constant 3 : i8
  %rsqrt64_v23 = hw.constant 3 : i8
  %rsqrt64_v24 = hw.constant 3 : i8
  %rsqrt64_v25 = hw.constant 3 : i8
  %rsqrt64_v26 = hw.constant 3 : i8
  %rsqrt64_v27 = hw.constant 3 : i8
  %rsqrt64_v28 = hw.constant 3 : i8
  %rsqrt64_v29 = hw.constant 3 : i8
  %rsqrt64_v30 = hw.constant 3 : i8
  %rsqrt64_v31 = hw.constant 3 : i8
  %rsqrt64_v32 = hw.constant 3 : i8
  %rsqrt64_v33 = hw.constant 3 : i8
  %rsqrt64_v34 = hw.constant 3 : i8
  %rsqrt64_v35 = hw.constant 3 : i8
  %rsqrt64_v36 = hw.constant 3 : i8
  %rsqrt64_v37 = hw.constant 3 : i8
  %rsqrt64_v38 = hw.constant 3 : i8
  %rsqrt64_v39 = hw.constant 3 : i8
  %rsqrt64_v40 = hw.constant 3 : i8
  %rsqrt64_v41 = hw.constant 3 : i8
  %rsqrt64_v42 = hw.constant 2 : i8
  %rsqrt64_v43 = hw.constant 2 : i8
  %rsqrt64_v44 = hw.constant 2 : i8
  %rsqrt64_v45 = hw.constant 2 : i8
  %rsqrt64_v46 = hw.constant 2 : i8
  %rsqrt64_v47 = hw.constant 2 : i8
  %rsqrt64_v48 = hw.constant 2 : i8
  %rsqrt64_v49 = hw.constant 2 : i8
  %rsqrt64_v50 = hw.constant 2 : i8
  %rsqrt64_v51 = hw.constant 2 : i8
  %rsqrt64_v52 = hw.constant 2 : i8
  %rsqrt64_v53 = hw.constant 2 : i8
  %rsqrt64_v54 = hw.constant 2 : i8
  %rsqrt64_v55 = hw.constant 2 : i8
  %rsqrt64_v56 = hw.constant 2 : i8
  %rsqrt64_v57 = hw.constant 2 : i8
  %rsqrt64_v58 = hw.constant 2 : i8
  %rsqrt64_v59 = hw.constant 2 : i8
  %rsqrt64_v60 = hw.constant 2 : i8
  %rsqrt64_v61 = hw.constant 2 : i8
  %rsqrt64_v62 = hw.constant 2 : i8
  %rsqrt64_v63 = hw.constant 2 : i8
  %rsqrt64_v64 = hw.constant 2 : i8
  %rsqrt64_v65 = comb.extract %addr from 0 : (i6) -> i1
  %rsqrt64_v66 = comb.extract %addr from 1 : (i6) -> i1
  %rsqrt64_v67 = comb.extract %addr from 2 : (i6) -> i1
  %rsqrt64_v68 = comb.extract %addr from 3 : (i6) -> i1
  %rsqrt64_v69 = comb.extract %addr from 4 : (i6) -> i1
  %rsqrt64_v70 = comb.extract %addr from 5 : (i6) -> i1
  %rsqrt64_v71 = comb.mux %rsqrt64_v65, %rsqrt64_v2, %rsqrt64_v1 : i8
  %rsqrt64_v72 = comb.mux %rsqrt64_v65, %rsqrt64_v4, %rsqrt64_v3 : i8
  %rsqrt64_v73 = comb.mux %rsqrt64_v65, %rsqrt64_v6, %rsqrt64_v5 : i8
  %rsqrt64_v74 = comb.mux %rsqrt64_v65, %rsqrt64_v8, %rsqrt64_v7 : i8
  %rsqrt64_v75 = comb.mux %rsqrt64_v65, %rsqrt64_v10, %rsqrt64_v9 : i8
  %rsqrt64_v76 = comb.mux %rsqrt64_v65, %rsqrt64_v12, %rsqrt64_v11 : i8
  %rsqrt64_v77 = comb.mux %rsqrt64_v65, %rsqrt64_v14, %rsqrt64_v13 : i8
  %rsqrt64_v78 = comb.mux %rsqrt64_v65, %rsqrt64_v16, %rsqrt64_v15 : i8
  %rsqrt64_v79 = comb.mux %rsqrt64_v65, %rsqrt64_v18, %rsqrt64_v17 : i8
  %rsqrt64_v80 = comb.mux %rsqrt64_v65, %rsqrt64_v20, %rsqrt64_v19 : i8
  %rsqrt64_v81 = comb.mux %rsqrt64_v65, %rsqrt64_v22, %rsqrt64_v21 : i8
  %rsqrt64_v82 = comb.mux %rsqrt64_v65, %rsqrt64_v24, %rsqrt64_v23 : i8
  %rsqrt64_v83 = comb.mux %rsqrt64_v65, %rsqrt64_v26, %rsqrt64_v25 : i8
  %rsqrt64_v84 = comb.mux %rsqrt64_v65, %rsqrt64_v28, %rsqrt64_v27 : i8
  %rsqrt64_v85 = comb.mux %rsqrt64_v65, %rsqrt64_v30, %rsqrt64_v29 : i8
  %rsqrt64_v86 = comb.mux %rsqrt64_v65, %rsqrt64_v32, %rsqrt64_v31 : i8
  %rsqrt64_v87 = comb.mux %rsqrt64_v65, %rsqrt64_v34, %rsqrt64_v33 : i8
  %rsqrt64_v88 = comb.mux %rsqrt64_v65, %rsqrt64_v36, %rsqrt64_v35 : i8
  %rsqrt64_v89 = comb.mux %rsqrt64_v65, %rsqrt64_v38, %rsqrt64_v37 : i8
  %rsqrt64_v90 = comb.mux %rsqrt64_v65, %rsqrt64_v40, %rsqrt64_v39 : i8
  %rsqrt64_v91 = comb.mux %rsqrt64_v65, %rsqrt64_v42, %rsqrt64_v41 : i8
  %rsqrt64_v92 = comb.mux %rsqrt64_v65, %rsqrt64_v44, %rsqrt64_v43 : i8
  %rsqrt64_v93 = comb.mux %rsqrt64_v65, %rsqrt64_v46, %rsqrt64_v45 : i8
  %rsqrt64_v94 = comb.mux %rsqrt64_v65, %rsqrt64_v48, %rsqrt64_v47 : i8
  %rsqrt64_v95 = comb.mux %rsqrt64_v65, %rsqrt64_v50, %rsqrt64_v49 : i8
  %rsqrt64_v96 = comb.mux %rsqrt64_v65, %rsqrt64_v52, %rsqrt64_v51 : i8
  %rsqrt64_v97 = comb.mux %rsqrt64_v65, %rsqrt64_v54, %rsqrt64_v53 : i8
  %rsqrt64_v98 = comb.mux %rsqrt64_v65, %rsqrt64_v56, %rsqrt64_v55 : i8
  %rsqrt64_v99 = comb.mux %rsqrt64_v65, %rsqrt64_v58, %rsqrt64_v57 : i8
  %rsqrt64_v100 = comb.mux %rsqrt64_v65, %rsqrt64_v60, %rsqrt64_v59 : i8
  %rsqrt64_v101 = comb.mux %rsqrt64_v65, %rsqrt64_v62, %rsqrt64_v61 : i8
  %rsqrt64_v102 = comb.mux %rsqrt64_v65, %rsqrt64_v64, %rsqrt64_v63 : i8
  %rsqrt64_v103 = comb.mux %rsqrt64_v66, %rsqrt64_v72, %rsqrt64_v71 : i8
  %rsqrt64_v104 = comb.mux %rsqrt64_v66, %rsqrt64_v74, %rsqrt64_v73 : i8
  %rsqrt64_v105 = comb.mux %rsqrt64_v66, %rsqrt64_v76, %rsqrt64_v75 : i8
  %rsqrt64_v106 = comb.mux %rsqrt64_v66, %rsqrt64_v78, %rsqrt64_v77 : i8
  %rsqrt64_v107 = comb.mux %rsqrt64_v66, %rsqrt64_v80, %rsqrt64_v79 : i8
  %rsqrt64_v108 = comb.mux %rsqrt64_v66, %rsqrt64_v82, %rsqrt64_v81 : i8
  %rsqrt64_v109 = comb.mux %rsqrt64_v66, %rsqrt64_v84, %rsqrt64_v83 : i8
  %rsqrt64_v110 = comb.mux %rsqrt64_v66, %rsqrt64_v86, %rsqrt64_v85 : i8
  %rsqrt64_v111 = comb.mux %rsqrt64_v66, %rsqrt64_v88, %rsqrt64_v87 : i8
  %rsqrt64_v112 = comb.mux %rsqrt64_v66, %rsqrt64_v90, %rsqrt64_v89 : i8
  %rsqrt64_v113 = comb.mux %rsqrt64_v66, %rsqrt64_v92, %rsqrt64_v91 : i8
  %rsqrt64_v114 = comb.mux %rsqrt64_v66, %rsqrt64_v94, %rsqrt64_v93 : i8
  %rsqrt64_v115 = comb.mux %rsqrt64_v66, %rsqrt64_v96, %rsqrt64_v95 : i8
  %rsqrt64_v116 = comb.mux %rsqrt64_v66, %rsqrt64_v98, %rsqrt64_v97 : i8
  %rsqrt64_v117 = comb.mux %rsqrt64_v66, %rsqrt64_v100, %rsqrt64_v99 : i8
  %rsqrt64_v118 = comb.mux %rsqrt64_v66, %rsqrt64_v102, %rsqrt64_v101 : i8
  %rsqrt64_v119 = comb.mux %rsqrt64_v67, %rsqrt64_v104, %rsqrt64_v103 : i8
  %rsqrt64_v120 = comb.mux %rsqrt64_v67, %rsqrt64_v106, %rsqrt64_v105 : i8
  %rsqrt64_v121 = comb.mux %rsqrt64_v67, %rsqrt64_v108, %rsqrt64_v107 : i8
  %rsqrt64_v122 = comb.mux %rsqrt64_v67, %rsqrt64_v110, %rsqrt64_v109 : i8
  %rsqrt64_v123 = comb.mux %rsqrt64_v67, %rsqrt64_v112, %rsqrt64_v111 : i8
  %rsqrt64_v124 = comb.mux %rsqrt64_v67, %rsqrt64_v114, %rsqrt64_v113 : i8
  %rsqrt64_v125 = comb.mux %rsqrt64_v67, %rsqrt64_v116, %rsqrt64_v115 : i8
  %rsqrt64_v126 = comb.mux %rsqrt64_v67, %rsqrt64_v118, %rsqrt64_v117 : i8
  %rsqrt64_v127 = comb.mux %rsqrt64_v68, %rsqrt64_v120, %rsqrt64_v119 : i8
  %rsqrt64_v128 = comb.mux %rsqrt64_v68, %rsqrt64_v122, %rsqrt64_v121 : i8
  %rsqrt64_v129 = comb.mux %rsqrt64_v68, %rsqrt64_v124, %rsqrt64_v123 : i8
  %rsqrt64_v130 = comb.mux %rsqrt64_v68, %rsqrt64_v126, %rsqrt64_v125 : i8
  %rsqrt64_v131 = comb.mux %rsqrt64_v69, %rsqrt64_v128, %rsqrt64_v127 : i8
  %rsqrt64_v132 = comb.mux %rsqrt64_v69, %rsqrt64_v130, %rsqrt64_v129 : i8
  %rsqrt64_v133 = comb.mux %rsqrt64_v70, %rsqrt64_v132, %rsqrt64_v131 : i8
  hw.output %rsqrt64_v133 : i8
}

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
// ---- embedding tables (tiny mux trees, hand-written) -------------------
hw.module @word_emb(in %id : i2, out h0 : i4, out h1 : i4) {
  %bit0 = comb.extract %id from 0 : (i2) -> i1
  %bit1 = comb.extract %id from 1 : (i2) -> i1
  %word_emb_c0_v0 = hw.constant -2 : i4
  %word_emb_c0_v1 = hw.constant -3 : i4
  %word_emb_c0_v2 = hw.constant 0 : i4
  %word_emb_c0_v3 = hw.constant -2 : i4
  %word_emb_c0_m0_0 = comb.mux %bit0, %word_emb_c0_v1, %word_emb_c0_v0 : i4
  %word_emb_c0_m0_2 = comb.mux %bit0, %word_emb_c0_v3, %word_emb_c0_v2 : i4
  %word_emb_c0_m1_0 = comb.mux %bit1, %word_emb_c0_m0_2, %word_emb_c0_m0_0 : i4
  %word_emb_c1_v0 = hw.constant -1 : i4
  %word_emb_c1_v1 = hw.constant 2 : i4
  %word_emb_c1_v2 = hw.constant 0 : i4
  %word_emb_c1_v3 = hw.constant -3 : i4
  %word_emb_c1_m0_0 = comb.mux %bit0, %word_emb_c1_v1, %word_emb_c1_v0 : i4
  %word_emb_c1_m0_2 = comb.mux %bit0, %word_emb_c1_v3, %word_emb_c1_v2 : i4
  %word_emb_c1_m1_0 = comb.mux %bit1, %word_emb_c1_m0_2, %word_emb_c1_m0_0 : i4
  hw.output %word_emb_c0_m1_0, %word_emb_c1_m1_0 : i4, i4
}
hw.module @pos_emb(in %id : i1, out h0 : i4, out h1 : i4) {
  %bit0 = comb.extract %id from 0 : (i1) -> i1
  %pos_emb_c0_v0 = hw.constant -3 : i4
  %pos_emb_c0_v1 = hw.constant 0 : i4
  %pos_emb_c0_m0_0 = comb.mux %bit0, %pos_emb_c0_v1, %pos_emb_c0_v0 : i4
  %pos_emb_c1_v0 = hw.constant -3 : i4
  %pos_emb_c1_v1 = hw.constant 1 : i4
  %pos_emb_c1_m0_0 = comb.mux %bit0, %pos_emb_c1_v1, %pos_emb_c1_v0 : i4
  hw.output %pos_emb_c0_m0_0, %pos_emb_c1_m0_0 : i4, i4
}
hw.module @type_emb(in %id : i1, out h0 : i4, out h1 : i4) {
  %bit0 = comb.extract %id from 0 : (i1) -> i1
  %type_emb_c0_v0 = hw.constant -1 : i4
  %type_emb_c0_v1 = hw.constant 3 : i4
  %type_emb_c0_m0_0 = comb.mux %bit0, %type_emb_c0_v1, %type_emb_c0_v0 : i4
  %type_emb_c1_v0 = hw.constant 3 : i4
  %type_emb_c1_v1 = hw.constant -3 : i4
  %type_emb_c1_m0_0 = comb.mux %bit0, %type_emb_c1_v1, %type_emb_c1_v0 : i4
  hw.output %type_emb_c0_m0_0, %type_emb_c1_m0_0 : i4, i4
}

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
// ---- layer 0 -----------------------------------------------------
hw.module @l0_q(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant 1 : i4
  %bias0 = hw.constant -1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 1 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant 3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l0_k(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant 3 : i4
  %bias0 = hw.constant -2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant -3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l0_v(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 3 : i4
  %w0_1 = hw.constant 2 : i4
  %bias0 = hw.constant 3 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 3 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant -1 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l0_o(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant -2 : i4
  %bias0 = hw.constant 2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -1 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant 3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l0_up(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y0_2 : i4, out y0_3 : i4, out y1_0 : i4, out y1_1 : i4, out y1_2 : i4, out y1_3 : i4) {
  %w0_0 = hw.constant -3 : i4
  %w0_1 = hw.constant 3 : i4
  %bias0 = hw.constant -2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 1 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant -2 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  %w2_0 = hw.constant 2 : i4
  %w2_1 = hw.constant 0 : i4
  %bias2 = hw.constant 0 : i16
  %acc0_2 = hw.instance "dot0_2" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc0_2b = comb.add %acc0_2, %bias2 : i16
  %y0_2 = hw.instance "rq0_2" @requant2(acc: %acc0_2b: i16) -> (y: i4)
  %acc1_2 = hw.instance "dot1_2" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc1_2b = comb.add %acc1_2, %bias2 : i16
  %y1_2 = hw.instance "rq1_2" @requant2(acc: %acc1_2b: i16) -> (y: i4)
  %w3_0 = hw.constant 1 : i4
  %w3_1 = hw.constant -2 : i4
  %bias3 = hw.constant -1 : i16
  %acc0_3 = hw.instance "dot0_3" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc0_3b = comb.add %acc0_3, %bias3 : i16
  %y0_3 = hw.instance "rq0_3" @requant2(acc: %acc0_3b: i16) -> (y: i4)
  %acc1_3 = hw.instance "dot1_3" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc1_3b = comb.add %acc1_3, %bias3 : i16
  %y1_3 = hw.instance "rq1_3" @requant2(acc: %acc1_3b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y0_2, %y0_3, %y1_0, %y1_1, %y1_2, %y1_3 : i4, i4, i4, i4, i4, i4, i4, i4
}
hw.module @l0_dn(in %x0_0 : i4, in %x0_1 : i4, in %x0_2 : i4, in %x0_3 : i4, in %x1_0 : i4, in %x1_1 : i4, in %x1_2 : i4, in %x1_3 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -3 : i4
  %w0_1 = hw.constant 3 : i4
  %w0_2 = hw.constant 3 : i4
  %w0_3 = hw.constant 1 : i4
  %bias0 = hw.constant 1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 3 : i4
  %w1_1 = hw.constant -1 : i4
  %w1_2 = hw.constant -3 : i4
  %w1_3 = hw.constant -1 : i4
  %bias1 = hw.constant 2 : i16
  %acc0_1 = hw.instance "dot0_1" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l0_ln1(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant 2 : i16
  %g1 = hw.constant 3 : i16
  %be0 = hw.constant 3 : i16
  %be1 = hw.constant -1 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
hw.module @l0_ln2(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant -1 : i16
  %g1 = hw.constant 3 : i16
  %be0 = hw.constant 3 : i16
  %be1 = hw.constant 1 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
// ---- layer 1 -----------------------------------------------------
hw.module @l1_q(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant 0 : i4
  %bias0 = hw.constant -1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 0 : i4
  %w1_1 = hw.constant 1 : i4
  %bias1 = hw.constant 0 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l1_k(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 0 : i4
  %w0_1 = hw.constant -2 : i4
  %bias0 = hw.constant -1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -2 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant 3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l1_v(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 3 : i4
  %w0_1 = hw.constant -3 : i4
  %bias0 = hw.constant 0 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant -3 : i4
  %bias1 = hw.constant 2 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l1_o(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -1 : i4
  %w0_1 = hw.constant 1 : i4
  %bias0 = hw.constant 0 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 1 : i4
  %w1_1 = hw.constant 2 : i4
  %bias1 = hw.constant 2 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l1_up(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y0_2 : i4, out y0_3 : i4, out y1_0 : i4, out y1_1 : i4, out y1_2 : i4, out y1_3 : i4) {
  %w0_0 = hw.constant -3 : i4
  %w0_1 = hw.constant 0 : i4
  %bias0 = hw.constant -1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -2 : i4
  %w1_1 = hw.constant 2 : i4
  %bias1 = hw.constant 0 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  %w2_0 = hw.constant 2 : i4
  %w2_1 = hw.constant 0 : i4
  %bias2 = hw.constant 2 : i16
  %acc0_2 = hw.instance "dot0_2" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc0_2b = comb.add %acc0_2, %bias2 : i16
  %y0_2 = hw.instance "rq0_2" @requant2(acc: %acc0_2b: i16) -> (y: i4)
  %acc1_2 = hw.instance "dot1_2" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc1_2b = comb.add %acc1_2, %bias2 : i16
  %y1_2 = hw.instance "rq1_2" @requant2(acc: %acc1_2b: i16) -> (y: i4)
  %w3_0 = hw.constant -1 : i4
  %w3_1 = hw.constant -2 : i4
  %bias3 = hw.constant 1 : i16
  %acc0_3 = hw.instance "dot0_3" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc0_3b = comb.add %acc0_3, %bias3 : i16
  %y0_3 = hw.instance "rq0_3" @requant2(acc: %acc0_3b: i16) -> (y: i4)
  %acc1_3 = hw.instance "dot1_3" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc1_3b = comb.add %acc1_3, %bias3 : i16
  %y1_3 = hw.instance "rq1_3" @requant2(acc: %acc1_3b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y0_2, %y0_3, %y1_0, %y1_1, %y1_2, %y1_3 : i4, i4, i4, i4, i4, i4, i4, i4
}
hw.module @l1_dn(in %x0_0 : i4, in %x0_1 : i4, in %x0_2 : i4, in %x0_3 : i4, in %x1_0 : i4, in %x1_1 : i4, in %x1_2 : i4, in %x1_3 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -1 : i4
  %w0_1 = hw.constant 2 : i4
  %w0_2 = hw.constant 1 : i4
  %w0_3 = hw.constant -2 : i4
  %bias0 = hw.constant 2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -1 : i4
  %w1_1 = hw.constant -3 : i4
  %w1_2 = hw.constant 3 : i4
  %w1_3 = hw.constant -3 : i4
  %bias1 = hw.constant -2 : i16
  %acc0_1 = hw.instance "dot0_1" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l1_ln1(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant -1 : i16
  %g1 = hw.constant -2 : i16
  %be0 = hw.constant 2 : i16
  %be1 = hw.constant -2 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
hw.module @l1_ln2(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant -1 : i16
  %g1 = hw.constant 3 : i16
  %be0 = hw.constant 1 : i16
  %be1 = hw.constant 1 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
// ---- layer 2 -----------------------------------------------------
hw.module @l2_q(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 3 : i4
  %w0_1 = hw.constant -2 : i4
  %bias0 = hw.constant -2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant -1 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l2_k(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 0 : i4
  %w0_1 = hw.constant -3 : i4
  %bias0 = hw.constant 2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant -3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l2_v(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -1 : i4
  %w0_1 = hw.constant 2 : i4
  %bias0 = hw.constant -3 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 2 : i4
  %w1_1 = hw.constant -1 : i4
  %bias1 = hw.constant -1 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l2_o(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -1 : i4
  %w0_1 = hw.constant -1 : i4
  %bias0 = hw.constant 2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -2 : i4
  %w1_1 = hw.constant 3 : i4
  %bias1 = hw.constant 0 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l2_up(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y0_2 : i4, out y0_3 : i4, out y1_0 : i4, out y1_1 : i4, out y1_2 : i4, out y1_3 : i4) {
  %w0_0 = hw.constant 3 : i4
  %w0_1 = hw.constant -3 : i4
  %bias0 = hw.constant -1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -1 : i4
  %w1_1 = hw.constant 1 : i4
  %bias1 = hw.constant 0 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  %w2_0 = hw.constant -2 : i4
  %w2_1 = hw.constant 0 : i4
  %bias2 = hw.constant 1 : i16
  %acc0_2 = hw.instance "dot0_2" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc0_2b = comb.add %acc0_2, %bias2 : i16
  %y0_2 = hw.instance "rq0_2" @requant2(acc: %acc0_2b: i16) -> (y: i4)
  %acc1_2 = hw.instance "dot1_2" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc1_2b = comb.add %acc1_2, %bias2 : i16
  %y1_2 = hw.instance "rq1_2" @requant2(acc: %acc1_2b: i16) -> (y: i4)
  %w3_0 = hw.constant -1 : i4
  %w3_1 = hw.constant -2 : i4
  %bias3 = hw.constant -2 : i16
  %acc0_3 = hw.instance "dot0_3" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc0_3b = comb.add %acc0_3, %bias3 : i16
  %y0_3 = hw.instance "rq0_3" @requant2(acc: %acc0_3b: i16) -> (y: i4)
  %acc1_3 = hw.instance "dot1_3" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc1_3b = comb.add %acc1_3, %bias3 : i16
  %y1_3 = hw.instance "rq1_3" @requant2(acc: %acc1_3b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y0_2, %y0_3, %y1_0, %y1_1, %y1_2, %y1_3 : i4, i4, i4, i4, i4, i4, i4, i4
}
hw.module @l2_dn(in %x0_0 : i4, in %x0_1 : i4, in %x0_2 : i4, in %x0_3 : i4, in %x1_0 : i4, in %x1_1 : i4, in %x1_2 : i4, in %x1_3 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -1 : i4
  %w0_1 = hw.constant 1 : i4
  %w0_2 = hw.constant -3 : i4
  %w0_3 = hw.constant -1 : i4
  %bias0 = hw.constant 3 : i16
  %acc0_0 = hw.instance "dot0_0" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant 0 : i4
  %w1_2 = hw.constant -2 : i4
  %w1_3 = hw.constant -1 : i4
  %bias1 = hw.constant 3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l2_ln1(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant 3 : i16
  %g1 = hw.constant 3 : i16
  %be0 = hw.constant 1 : i16
  %be1 = hw.constant 2 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
hw.module @l2_ln2(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant -1 : i16
  %g1 = hw.constant -1 : i16
  %be0 = hw.constant 1 : i16
  %be1 = hw.constant -3 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
// ---- layer 3 -----------------------------------------------------
hw.module @l3_q(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 0 : i4
  %w0_1 = hw.constant -2 : i4
  %bias0 = hw.constant -3 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 0 : i4
  %w1_1 = hw.constant -2 : i4
  %bias1 = hw.constant -3 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l3_k(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -3 : i4
  %w0_1 = hw.constant -3 : i4
  %bias0 = hw.constant 1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 2 : i4
  %w1_1 = hw.constant -2 : i4
  %bias1 = hw.constant 2 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l3_v(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant 1 : i4
  %bias0 = hw.constant 0 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant 1 : i4
  %bias1 = hw.constant 1 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l3_o(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant -1 : i4
  %bias0 = hw.constant 3 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -3 : i4
  %w1_1 = hw.constant -3 : i4
  %bias1 = hw.constant 1 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l3_up(in %x0_0 : i4, in %x0_1 : i4, in %x1_0 : i4, in %x1_1 : i4, out y0_0 : i4, out y0_1 : i4, out y0_2 : i4, out y0_3 : i4, out y1_0 : i4, out y1_1 : i4, out y1_2 : i4, out y1_3 : i4) {
  %w0_0 = hw.constant -2 : i4
  %w0_1 = hw.constant 0 : i4
  %bias0 = hw.constant -2 : i16
  %acc0_0 = hw.instance "dot0_0" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w0_0: i4, b1: %w0_1: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant -2 : i4
  %w1_1 = hw.constant -2 : i4
  %bias1 = hw.constant 0 : i16
  %acc0_1 = hw.instance "dot0_1" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w1_0: i4, b1: %w1_1: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  %w2_0 = hw.constant 0 : i4
  %w2_1 = hw.constant 0 : i4
  %bias2 = hw.constant 0 : i16
  %acc0_2 = hw.instance "dot0_2" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc0_2b = comb.add %acc0_2, %bias2 : i16
  %y0_2 = hw.instance "rq0_2" @requant2(acc: %acc0_2b: i16) -> (y: i4)
  %acc1_2 = hw.instance "dot1_2" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w2_0: i4, b1: %w2_1: i4) -> (y: i16)
  %acc1_2b = comb.add %acc1_2, %bias2 : i16
  %y1_2 = hw.instance "rq1_2" @requant2(acc: %acc1_2b: i16) -> (y: i4)
  %w3_0 = hw.constant 0 : i4
  %w3_1 = hw.constant -3 : i4
  %bias3 = hw.constant -2 : i16
  %acc0_3 = hw.instance "dot0_3" @dot2(a0: %x0_0: i4, a1: %x0_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc0_3b = comb.add %acc0_3, %bias3 : i16
  %y0_3 = hw.instance "rq0_3" @requant2(acc: %acc0_3b: i16) -> (y: i4)
  %acc1_3 = hw.instance "dot1_3" @dot2(a0: %x1_0: i4, a1: %x1_1: i4, b0: %w3_0: i4, b1: %w3_1: i4) -> (y: i16)
  %acc1_3b = comb.add %acc1_3, %bias3 : i16
  %y1_3 = hw.instance "rq1_3" @requant2(acc: %acc1_3b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y0_2, %y0_3, %y1_0, %y1_1, %y1_2, %y1_3 : i4, i4, i4, i4, i4, i4, i4, i4
}
hw.module @l3_dn(in %x0_0 : i4, in %x0_1 : i4, in %x0_2 : i4, in %x0_3 : i4, in %x1_0 : i4, in %x1_1 : i4, in %x1_2 : i4, in %x1_3 : i4, out y0_0 : i4, out y0_1 : i4, out y1_0 : i4, out y1_1 : i4) {
  %w0_0 = hw.constant 2 : i4
  %w0_1 = hw.constant 0 : i4
  %w0_2 = hw.constant 3 : i4
  %w0_3 = hw.constant -2 : i4
  %bias0 = hw.constant -1 : i16
  %acc0_0 = hw.instance "dot0_0" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc0_0b = comb.add %acc0_0, %bias0 : i16
  %y0_0 = hw.instance "rq0_0" @requant2(acc: %acc0_0b: i16) -> (y: i4)
  %acc1_0 = hw.instance "dot1_0" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w0_0: i4, b1: %w0_1: i4, b2: %w0_2: i4, b3: %w0_3: i4) -> (y: i16)
  %acc1_0b = comb.add %acc1_0, %bias0 : i16
  %y1_0 = hw.instance "rq1_0" @requant2(acc: %acc1_0b: i16) -> (y: i4)
  %w1_0 = hw.constant 0 : i4
  %w1_1 = hw.constant -2 : i4
  %w1_2 = hw.constant -3 : i4
  %w1_3 = hw.constant -3 : i4
  %bias1 = hw.constant -1 : i16
  %acc0_1 = hw.instance "dot0_1" @dot4(a0: %x0_0: i4, a1: %x0_1: i4, a2: %x0_2: i4, a3: %x0_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc0_1b = comb.add %acc0_1, %bias1 : i16
  %y0_1 = hw.instance "rq0_1" @requant2(acc: %acc0_1b: i16) -> (y: i4)
  %acc1_1 = hw.instance "dot1_1" @dot4(a0: %x1_0: i4, a1: %x1_1: i4, a2: %x1_2: i4, a3: %x1_3: i4, b0: %w1_0: i4, b1: %w1_1: i4, b2: %w1_2: i4, b3: %w1_3: i4) -> (y: i16)
  %acc1_1b = comb.add %acc1_1, %bias1 : i16
  %y1_1 = hw.instance "rq1_1" @requant2(acc: %acc1_1b: i16) -> (y: i4)
  hw.output %y0_0, %y0_1, %y1_0, %y1_1 : i4, i4, i4, i4
}
hw.module @l3_ln1(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant -1 : i16
  %g1 = hw.constant 3 : i16
  %be0 = hw.constant 0 : i16
  %be1 = hw.constant 2 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
hw.module @l3_ln2(in %x0 : i4, in %x1 : i4, out y0 : i4, out y1 : i4) {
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
  %g0 = hw.constant -2 : i16
  %g1 = hw.constant 1 : i16
  %be0 = hw.constant -2 : i16
  %be1 = hw.constant 3 : i16
  %p0 = comb.mul %sc0s, %g0 : i16
  %p1 = comb.mul %sc1s, %g1 : i16
  %n0 = comb.add %p0, %be0 : i16
  %n1 = comb.add %p1, %be1 : i16
  %y0 = hw.instance "cl0" @clamp4(v: %n0: i16) -> (y: i4)
  %y1 = hw.instance "cl1" @clamp4(v: %n1: i16) -> (y: i4)
  hw.output %y0, %y1 : i4, i4
}
hw.module @l0(in %x00 : i4, in %x01 : i4, in %x10 : i4, in %x11 : i4,
                 in %keep0 : i1, in %keep1 : i1, out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {
  %negeight = hw.constant -8 : i4
  %q00,%q01,%q10,%q11 = hw.instance "q" @l0_q(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %k00,%k01,%k10,%k11 = hw.instance "k" @l0_k(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %v00,%v01,%v10,%v11 = hw.instance "v" @l0_v(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %z_0_0 = hw.constant 0 : i16
  %s0_0_0 = hw.instance "s000" @mac(x: %q00: i4, w: %k00: i4, acc: %z_0_0: i16) -> (y: i16)
  %s0_0_1 = hw.instance "s001" @mac(x: %q00: i4, w: %k10: i4, acc: %z_0_0: i16) -> (y: i16)
  %p0_0_0,%p0_0_1 = hw.instance "sm00" @softmax2row(s0: %s0_0_0: i16, s1: %s0_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_0 = hw.instance "ch00" @ctxHead(p0: %p0_0_0: i4, p1: %p0_0_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_0_1 = hw.constant 0 : i16
  %s0_1_0 = hw.instance "s010" @mac(x: %q10: i4, w: %k00: i4, acc: %z_0_1: i16) -> (y: i16)
  %s0_1_1 = hw.instance "s011" @mac(x: %q10: i4, w: %k10: i4, acc: %z_0_1: i16) -> (y: i16)
  %p0_1_0,%p0_1_1 = hw.instance "sm01" @softmax2row(s0: %s0_1_0: i16, s1: %s0_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_1 = hw.instance "ch01" @ctxHead(p0: %p0_1_0: i4, p1: %p0_1_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_1_0 = hw.constant 0 : i16
  %s1_0_0 = hw.instance "s100" @mac(x: %q01: i4, w: %k01: i4, acc: %z_1_0: i16) -> (y: i16)
  %s1_0_1 = hw.instance "s101" @mac(x: %q01: i4, w: %k11: i4, acc: %z_1_0: i16) -> (y: i16)
  %p1_0_0,%p1_0_1 = hw.instance "sm10" @softmax2row(s0: %s1_0_0: i16, s1: %s1_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_0 = hw.instance "ch10" @ctxHead(p0: %p1_0_0: i4, p1: %p1_0_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %z_1_1 = hw.constant 0 : i16
  %s1_1_0 = hw.instance "s110" @mac(x: %q11: i4, w: %k01: i4, acc: %z_1_1: i16) -> (y: i16)
  %s1_1_1 = hw.instance "s111" @mac(x: %q11: i4, w: %k11: i4, acc: %z_1_1: i16) -> (y: i16)
  %p1_1_0,%p1_1_1 = hw.instance "sm11" @softmax2row(s0: %s1_1_0: i16, s1: %s1_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_1 = hw.instance "ch11" @ctxHead(p0: %p1_1_0: i4, p1: %p1_1_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %ao00,%ao01,%ao10,%ao11 = hw.instance "o" @l0_o(x0_0: %ctx0_0: i4, x0_1: %ctx1_0: i4, x1_0: %ctx0_1: i4, x1_1: %ctx1_1: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r100 = hw.instance "ra00" @clampAdd(a: %x00: i4, b: %ao00: i4) -> (y: i4)
  %r101 = hw.instance "ra01" @clampAdd(a: %x01: i4, b: %ao01: i4) -> (y: i4)
  %r110 = hw.instance "ra10" @clampAdd(a: %x10: i4, b: %ao10: i4) -> (y: i4)
  %r111 = hw.instance "ra11" @clampAdd(a: %x11: i4, b: %ao11: i4) -> (y: i4)
  %n100,%n101 = hw.instance "ln1a" @l0_ln1(x0: %r100: i4, x1: %r101: i4) -> (y0: i4, y1: i4)
  %n110,%n111 = hw.instance "ln1b" @l0_ln1(x0: %r110: i4, x1: %r111: i4) -> (y0: i4, y1: i4)
  %u00,%u01,%u02,%u03,%u10,%u11,%u12,%u13 = hw.instance "up" @l0_up(x0_0: %n100: i4, x0_1: %n101: i4, x1_0: %n110: i4, x1_1: %n111: i4) -> (y0_0: i4, y0_1: i4, y0_2: i4, y0_3: i4, y1_0: i4, y1_1: i4, y1_2: i4, y1_3: i4)
  %l0_g00_addr = comb.add %u00, %negeight : i4
  %l0_g00_g = hw.instance "l0_g00" @gelu16(addr: %l0_g00_addr: i4) -> (y: i4)
  %l0_g01_addr = comb.add %u01, %negeight : i4
  %l0_g01_g = hw.instance "l0_g01" @gelu16(addr: %l0_g01_addr: i4) -> (y: i4)
  %l0_g02_addr = comb.add %u02, %negeight : i4
  %l0_g02_g = hw.instance "l0_g02" @gelu16(addr: %l0_g02_addr: i4) -> (y: i4)
  %l0_g03_addr = comb.add %u03, %negeight : i4
  %l0_g03_g = hw.instance "l0_g03" @gelu16(addr: %l0_g03_addr: i4) -> (y: i4)
  %l0_g10_addr = comb.add %u10, %negeight : i4
  %l0_g10_g = hw.instance "l0_g10" @gelu16(addr: %l0_g10_addr: i4) -> (y: i4)
  %l0_g11_addr = comb.add %u11, %negeight : i4
  %l0_g11_g = hw.instance "l0_g11" @gelu16(addr: %l0_g11_addr: i4) -> (y: i4)
  %l0_g12_addr = comb.add %u12, %negeight : i4
  %l0_g12_g = hw.instance "l0_g12" @gelu16(addr: %l0_g12_addr: i4) -> (y: i4)
  %l0_g13_addr = comb.add %u13, %negeight : i4
  %l0_g13_g = hw.instance "l0_g13" @gelu16(addr: %l0_g13_addr: i4) -> (y: i4)
  %d00,%d01,%d10,%d11 = hw.instance "dn" @l0_dn(x0_0: %l0_g00_g: i4, x0_1: %l0_g01_g: i4, x0_2: %l0_g02_g: i4, x0_3: %l0_g03_g: i4, x1_0: %l0_g10_g: i4, x1_1: %l0_g11_g: i4, x1_2: %l0_g12_g: i4, x1_3: %l0_g13_g: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r200 = hw.instance "rb00" @clampAdd(a: %n100: i4, b: %d00: i4) -> (y: i4)
  %r201 = hw.instance "rb01" @clampAdd(a: %n101: i4, b: %d01: i4) -> (y: i4)
  %r210 = hw.instance "rb10" @clampAdd(a: %n110: i4, b: %d10: i4) -> (y: i4)
  %r211 = hw.instance "rb11" @clampAdd(a: %n111: i4, b: %d11: i4) -> (y: i4)
  %y00,%y01 = hw.instance "ln2a" @l0_ln2(x0: %r200: i4, x1: %r201: i4) -> (y0: i4, y1: i4)
  %y10,%y11 = hw.instance "ln2b" @l0_ln2(x0: %r210: i4, x1: %r211: i4) -> (y0: i4, y1: i4)
  hw.output %y00, %y01, %y10, %y11 : i4, i4, i4, i4
}
hw.module @l1(in %x00 : i4, in %x01 : i4, in %x10 : i4, in %x11 : i4,
                 in %keep0 : i1, in %keep1 : i1, out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {
  %negeight = hw.constant -8 : i4
  %q00,%q01,%q10,%q11 = hw.instance "q" @l1_q(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %k00,%k01,%k10,%k11 = hw.instance "k" @l1_k(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %v00,%v01,%v10,%v11 = hw.instance "v" @l1_v(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %z_0_0 = hw.constant 0 : i16
  %s0_0_0 = hw.instance "s000" @mac(x: %q00: i4, w: %k00: i4, acc: %z_0_0: i16) -> (y: i16)
  %s0_0_1 = hw.instance "s001" @mac(x: %q00: i4, w: %k10: i4, acc: %z_0_0: i16) -> (y: i16)
  %p0_0_0,%p0_0_1 = hw.instance "sm00" @softmax2row(s0: %s0_0_0: i16, s1: %s0_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_0 = hw.instance "ch00" @ctxHead(p0: %p0_0_0: i4, p1: %p0_0_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_0_1 = hw.constant 0 : i16
  %s0_1_0 = hw.instance "s010" @mac(x: %q10: i4, w: %k00: i4, acc: %z_0_1: i16) -> (y: i16)
  %s0_1_1 = hw.instance "s011" @mac(x: %q10: i4, w: %k10: i4, acc: %z_0_1: i16) -> (y: i16)
  %p0_1_0,%p0_1_1 = hw.instance "sm01" @softmax2row(s0: %s0_1_0: i16, s1: %s0_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_1 = hw.instance "ch01" @ctxHead(p0: %p0_1_0: i4, p1: %p0_1_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_1_0 = hw.constant 0 : i16
  %s1_0_0 = hw.instance "s100" @mac(x: %q01: i4, w: %k01: i4, acc: %z_1_0: i16) -> (y: i16)
  %s1_0_1 = hw.instance "s101" @mac(x: %q01: i4, w: %k11: i4, acc: %z_1_0: i16) -> (y: i16)
  %p1_0_0,%p1_0_1 = hw.instance "sm10" @softmax2row(s0: %s1_0_0: i16, s1: %s1_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_0 = hw.instance "ch10" @ctxHead(p0: %p1_0_0: i4, p1: %p1_0_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %z_1_1 = hw.constant 0 : i16
  %s1_1_0 = hw.instance "s110" @mac(x: %q11: i4, w: %k01: i4, acc: %z_1_1: i16) -> (y: i16)
  %s1_1_1 = hw.instance "s111" @mac(x: %q11: i4, w: %k11: i4, acc: %z_1_1: i16) -> (y: i16)
  %p1_1_0,%p1_1_1 = hw.instance "sm11" @softmax2row(s0: %s1_1_0: i16, s1: %s1_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_1 = hw.instance "ch11" @ctxHead(p0: %p1_1_0: i4, p1: %p1_1_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %ao00,%ao01,%ao10,%ao11 = hw.instance "o" @l1_o(x0_0: %ctx0_0: i4, x0_1: %ctx1_0: i4, x1_0: %ctx0_1: i4, x1_1: %ctx1_1: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r100 = hw.instance "ra00" @clampAdd(a: %x00: i4, b: %ao00: i4) -> (y: i4)
  %r101 = hw.instance "ra01" @clampAdd(a: %x01: i4, b: %ao01: i4) -> (y: i4)
  %r110 = hw.instance "ra10" @clampAdd(a: %x10: i4, b: %ao10: i4) -> (y: i4)
  %r111 = hw.instance "ra11" @clampAdd(a: %x11: i4, b: %ao11: i4) -> (y: i4)
  %n100,%n101 = hw.instance "ln1a" @l1_ln1(x0: %r100: i4, x1: %r101: i4) -> (y0: i4, y1: i4)
  %n110,%n111 = hw.instance "ln1b" @l1_ln1(x0: %r110: i4, x1: %r111: i4) -> (y0: i4, y1: i4)
  %u00,%u01,%u02,%u03,%u10,%u11,%u12,%u13 = hw.instance "up" @l1_up(x0_0: %n100: i4, x0_1: %n101: i4, x1_0: %n110: i4, x1_1: %n111: i4) -> (y0_0: i4, y0_1: i4, y0_2: i4, y0_3: i4, y1_0: i4, y1_1: i4, y1_2: i4, y1_3: i4)
  %l1_g00_addr = comb.add %u00, %negeight : i4
  %l1_g00_g = hw.instance "l1_g00" @gelu16(addr: %l1_g00_addr: i4) -> (y: i4)
  %l1_g01_addr = comb.add %u01, %negeight : i4
  %l1_g01_g = hw.instance "l1_g01" @gelu16(addr: %l1_g01_addr: i4) -> (y: i4)
  %l1_g02_addr = comb.add %u02, %negeight : i4
  %l1_g02_g = hw.instance "l1_g02" @gelu16(addr: %l1_g02_addr: i4) -> (y: i4)
  %l1_g03_addr = comb.add %u03, %negeight : i4
  %l1_g03_g = hw.instance "l1_g03" @gelu16(addr: %l1_g03_addr: i4) -> (y: i4)
  %l1_g10_addr = comb.add %u10, %negeight : i4
  %l1_g10_g = hw.instance "l1_g10" @gelu16(addr: %l1_g10_addr: i4) -> (y: i4)
  %l1_g11_addr = comb.add %u11, %negeight : i4
  %l1_g11_g = hw.instance "l1_g11" @gelu16(addr: %l1_g11_addr: i4) -> (y: i4)
  %l1_g12_addr = comb.add %u12, %negeight : i4
  %l1_g12_g = hw.instance "l1_g12" @gelu16(addr: %l1_g12_addr: i4) -> (y: i4)
  %l1_g13_addr = comb.add %u13, %negeight : i4
  %l1_g13_g = hw.instance "l1_g13" @gelu16(addr: %l1_g13_addr: i4) -> (y: i4)
  %d00,%d01,%d10,%d11 = hw.instance "dn" @l1_dn(x0_0: %l1_g00_g: i4, x0_1: %l1_g01_g: i4, x0_2: %l1_g02_g: i4, x0_3: %l1_g03_g: i4, x1_0: %l1_g10_g: i4, x1_1: %l1_g11_g: i4, x1_2: %l1_g12_g: i4, x1_3: %l1_g13_g: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r200 = hw.instance "rb00" @clampAdd(a: %n100: i4, b: %d00: i4) -> (y: i4)
  %r201 = hw.instance "rb01" @clampAdd(a: %n101: i4, b: %d01: i4) -> (y: i4)
  %r210 = hw.instance "rb10" @clampAdd(a: %n110: i4, b: %d10: i4) -> (y: i4)
  %r211 = hw.instance "rb11" @clampAdd(a: %n111: i4, b: %d11: i4) -> (y: i4)
  %y00,%y01 = hw.instance "ln2a" @l1_ln2(x0: %r200: i4, x1: %r201: i4) -> (y0: i4, y1: i4)
  %y10,%y11 = hw.instance "ln2b" @l1_ln2(x0: %r210: i4, x1: %r211: i4) -> (y0: i4, y1: i4)
  hw.output %y00, %y01, %y10, %y11 : i4, i4, i4, i4
}
hw.module @l2(in %x00 : i4, in %x01 : i4, in %x10 : i4, in %x11 : i4,
                 in %keep0 : i1, in %keep1 : i1, out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {
  %negeight = hw.constant -8 : i4
  %q00,%q01,%q10,%q11 = hw.instance "q" @l2_q(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %k00,%k01,%k10,%k11 = hw.instance "k" @l2_k(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %v00,%v01,%v10,%v11 = hw.instance "v" @l2_v(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %z_0_0 = hw.constant 0 : i16
  %s0_0_0 = hw.instance "s000" @mac(x: %q00: i4, w: %k00: i4, acc: %z_0_0: i16) -> (y: i16)
  %s0_0_1 = hw.instance "s001" @mac(x: %q00: i4, w: %k10: i4, acc: %z_0_0: i16) -> (y: i16)
  %p0_0_0,%p0_0_1 = hw.instance "sm00" @softmax2row(s0: %s0_0_0: i16, s1: %s0_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_0 = hw.instance "ch00" @ctxHead(p0: %p0_0_0: i4, p1: %p0_0_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_0_1 = hw.constant 0 : i16
  %s0_1_0 = hw.instance "s010" @mac(x: %q10: i4, w: %k00: i4, acc: %z_0_1: i16) -> (y: i16)
  %s0_1_1 = hw.instance "s011" @mac(x: %q10: i4, w: %k10: i4, acc: %z_0_1: i16) -> (y: i16)
  %p0_1_0,%p0_1_1 = hw.instance "sm01" @softmax2row(s0: %s0_1_0: i16, s1: %s0_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_1 = hw.instance "ch01" @ctxHead(p0: %p0_1_0: i4, p1: %p0_1_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_1_0 = hw.constant 0 : i16
  %s1_0_0 = hw.instance "s100" @mac(x: %q01: i4, w: %k01: i4, acc: %z_1_0: i16) -> (y: i16)
  %s1_0_1 = hw.instance "s101" @mac(x: %q01: i4, w: %k11: i4, acc: %z_1_0: i16) -> (y: i16)
  %p1_0_0,%p1_0_1 = hw.instance "sm10" @softmax2row(s0: %s1_0_0: i16, s1: %s1_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_0 = hw.instance "ch10" @ctxHead(p0: %p1_0_0: i4, p1: %p1_0_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %z_1_1 = hw.constant 0 : i16
  %s1_1_0 = hw.instance "s110" @mac(x: %q11: i4, w: %k01: i4, acc: %z_1_1: i16) -> (y: i16)
  %s1_1_1 = hw.instance "s111" @mac(x: %q11: i4, w: %k11: i4, acc: %z_1_1: i16) -> (y: i16)
  %p1_1_0,%p1_1_1 = hw.instance "sm11" @softmax2row(s0: %s1_1_0: i16, s1: %s1_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_1 = hw.instance "ch11" @ctxHead(p0: %p1_1_0: i4, p1: %p1_1_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %ao00,%ao01,%ao10,%ao11 = hw.instance "o" @l2_o(x0_0: %ctx0_0: i4, x0_1: %ctx1_0: i4, x1_0: %ctx0_1: i4, x1_1: %ctx1_1: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r100 = hw.instance "ra00" @clampAdd(a: %x00: i4, b: %ao00: i4) -> (y: i4)
  %r101 = hw.instance "ra01" @clampAdd(a: %x01: i4, b: %ao01: i4) -> (y: i4)
  %r110 = hw.instance "ra10" @clampAdd(a: %x10: i4, b: %ao10: i4) -> (y: i4)
  %r111 = hw.instance "ra11" @clampAdd(a: %x11: i4, b: %ao11: i4) -> (y: i4)
  %n100,%n101 = hw.instance "ln1a" @l2_ln1(x0: %r100: i4, x1: %r101: i4) -> (y0: i4, y1: i4)
  %n110,%n111 = hw.instance "ln1b" @l2_ln1(x0: %r110: i4, x1: %r111: i4) -> (y0: i4, y1: i4)
  %u00,%u01,%u02,%u03,%u10,%u11,%u12,%u13 = hw.instance "up" @l2_up(x0_0: %n100: i4, x0_1: %n101: i4, x1_0: %n110: i4, x1_1: %n111: i4) -> (y0_0: i4, y0_1: i4, y0_2: i4, y0_3: i4, y1_0: i4, y1_1: i4, y1_2: i4, y1_3: i4)
  %l2_g00_addr = comb.add %u00, %negeight : i4
  %l2_g00_g = hw.instance "l2_g00" @gelu16(addr: %l2_g00_addr: i4) -> (y: i4)
  %l2_g01_addr = comb.add %u01, %negeight : i4
  %l2_g01_g = hw.instance "l2_g01" @gelu16(addr: %l2_g01_addr: i4) -> (y: i4)
  %l2_g02_addr = comb.add %u02, %negeight : i4
  %l2_g02_g = hw.instance "l2_g02" @gelu16(addr: %l2_g02_addr: i4) -> (y: i4)
  %l2_g03_addr = comb.add %u03, %negeight : i4
  %l2_g03_g = hw.instance "l2_g03" @gelu16(addr: %l2_g03_addr: i4) -> (y: i4)
  %l2_g10_addr = comb.add %u10, %negeight : i4
  %l2_g10_g = hw.instance "l2_g10" @gelu16(addr: %l2_g10_addr: i4) -> (y: i4)
  %l2_g11_addr = comb.add %u11, %negeight : i4
  %l2_g11_g = hw.instance "l2_g11" @gelu16(addr: %l2_g11_addr: i4) -> (y: i4)
  %l2_g12_addr = comb.add %u12, %negeight : i4
  %l2_g12_g = hw.instance "l2_g12" @gelu16(addr: %l2_g12_addr: i4) -> (y: i4)
  %l2_g13_addr = comb.add %u13, %negeight : i4
  %l2_g13_g = hw.instance "l2_g13" @gelu16(addr: %l2_g13_addr: i4) -> (y: i4)
  %d00,%d01,%d10,%d11 = hw.instance "dn" @l2_dn(x0_0: %l2_g00_g: i4, x0_1: %l2_g01_g: i4, x0_2: %l2_g02_g: i4, x0_3: %l2_g03_g: i4, x1_0: %l2_g10_g: i4, x1_1: %l2_g11_g: i4, x1_2: %l2_g12_g: i4, x1_3: %l2_g13_g: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r200 = hw.instance "rb00" @clampAdd(a: %n100: i4, b: %d00: i4) -> (y: i4)
  %r201 = hw.instance "rb01" @clampAdd(a: %n101: i4, b: %d01: i4) -> (y: i4)
  %r210 = hw.instance "rb10" @clampAdd(a: %n110: i4, b: %d10: i4) -> (y: i4)
  %r211 = hw.instance "rb11" @clampAdd(a: %n111: i4, b: %d11: i4) -> (y: i4)
  %y00,%y01 = hw.instance "ln2a" @l2_ln2(x0: %r200: i4, x1: %r201: i4) -> (y0: i4, y1: i4)
  %y10,%y11 = hw.instance "ln2b" @l2_ln2(x0: %r210: i4, x1: %r211: i4) -> (y0: i4, y1: i4)
  hw.output %y00, %y01, %y10, %y11 : i4, i4, i4, i4
}
hw.module @l3(in %x00 : i4, in %x01 : i4, in %x10 : i4, in %x11 : i4,
                 in %keep0 : i1, in %keep1 : i1, out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {
  %negeight = hw.constant -8 : i4
  %q00,%q01,%q10,%q11 = hw.instance "q" @l3_q(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %k00,%k01,%k10,%k11 = hw.instance "k" @l3_k(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %v00,%v01,%v10,%v11 = hw.instance "v" @l3_v(x0_0: %x00: i4, x0_1: %x01: i4, x1_0: %x10: i4, x1_1: %x11: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %z_0_0 = hw.constant 0 : i16
  %s0_0_0 = hw.instance "s000" @mac(x: %q00: i4, w: %k00: i4, acc: %z_0_0: i16) -> (y: i16)
  %s0_0_1 = hw.instance "s001" @mac(x: %q00: i4, w: %k10: i4, acc: %z_0_0: i16) -> (y: i16)
  %p0_0_0,%p0_0_1 = hw.instance "sm00" @softmax2row(s0: %s0_0_0: i16, s1: %s0_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_0 = hw.instance "ch00" @ctxHead(p0: %p0_0_0: i4, p1: %p0_0_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_0_1 = hw.constant 0 : i16
  %s0_1_0 = hw.instance "s010" @mac(x: %q10: i4, w: %k00: i4, acc: %z_0_1: i16) -> (y: i16)
  %s0_1_1 = hw.instance "s011" @mac(x: %q10: i4, w: %k10: i4, acc: %z_0_1: i16) -> (y: i16)
  %p0_1_0,%p0_1_1 = hw.instance "sm01" @softmax2row(s0: %s0_1_0: i16, s1: %s0_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx0_1 = hw.instance "ch01" @ctxHead(p0: %p0_1_0: i4, p1: %p0_1_1: i4, v0: %v00: i4, v1: %v10: i4) -> (y: i4)
  %z_1_0 = hw.constant 0 : i16
  %s1_0_0 = hw.instance "s100" @mac(x: %q01: i4, w: %k01: i4, acc: %z_1_0: i16) -> (y: i16)
  %s1_0_1 = hw.instance "s101" @mac(x: %q01: i4, w: %k11: i4, acc: %z_1_0: i16) -> (y: i16)
  %p1_0_0,%p1_0_1 = hw.instance "sm10" @softmax2row(s0: %s1_0_0: i16, s1: %s1_0_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_0 = hw.instance "ch10" @ctxHead(p0: %p1_0_0: i4, p1: %p1_0_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %z_1_1 = hw.constant 0 : i16
  %s1_1_0 = hw.instance "s110" @mac(x: %q11: i4, w: %k01: i4, acc: %z_1_1: i16) -> (y: i16)
  %s1_1_1 = hw.instance "s111" @mac(x: %q11: i4, w: %k11: i4, acc: %z_1_1: i16) -> (y: i16)
  %p1_1_0,%p1_1_1 = hw.instance "sm11" @softmax2row(s0: %s1_1_0: i16, s1: %s1_1_1: i16, keep0: %keep0: i1, keep1: %keep1: i1) -> (p0: i4, p1: i4)
  %ctx1_1 = hw.instance "ch11" @ctxHead(p0: %p1_1_0: i4, p1: %p1_1_1: i4, v0: %v01: i4, v1: %v11: i4) -> (y: i4)
  %ao00,%ao01,%ao10,%ao11 = hw.instance "o" @l3_o(x0_0: %ctx0_0: i4, x0_1: %ctx1_0: i4, x1_0: %ctx0_1: i4, x1_1: %ctx1_1: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r100 = hw.instance "ra00" @clampAdd(a: %x00: i4, b: %ao00: i4) -> (y: i4)
  %r101 = hw.instance "ra01" @clampAdd(a: %x01: i4, b: %ao01: i4) -> (y: i4)
  %r110 = hw.instance "ra10" @clampAdd(a: %x10: i4, b: %ao10: i4) -> (y: i4)
  %r111 = hw.instance "ra11" @clampAdd(a: %x11: i4, b: %ao11: i4) -> (y: i4)
  %n100,%n101 = hw.instance "ln1a" @l3_ln1(x0: %r100: i4, x1: %r101: i4) -> (y0: i4, y1: i4)
  %n110,%n111 = hw.instance "ln1b" @l3_ln1(x0: %r110: i4, x1: %r111: i4) -> (y0: i4, y1: i4)
  %u00,%u01,%u02,%u03,%u10,%u11,%u12,%u13 = hw.instance "up" @l3_up(x0_0: %n100: i4, x0_1: %n101: i4, x1_0: %n110: i4, x1_1: %n111: i4) -> (y0_0: i4, y0_1: i4, y0_2: i4, y0_3: i4, y1_0: i4, y1_1: i4, y1_2: i4, y1_3: i4)
  %l3_g00_addr = comb.add %u00, %negeight : i4
  %l3_g00_g = hw.instance "l3_g00" @gelu16(addr: %l3_g00_addr: i4) -> (y: i4)
  %l3_g01_addr = comb.add %u01, %negeight : i4
  %l3_g01_g = hw.instance "l3_g01" @gelu16(addr: %l3_g01_addr: i4) -> (y: i4)
  %l3_g02_addr = comb.add %u02, %negeight : i4
  %l3_g02_g = hw.instance "l3_g02" @gelu16(addr: %l3_g02_addr: i4) -> (y: i4)
  %l3_g03_addr = comb.add %u03, %negeight : i4
  %l3_g03_g = hw.instance "l3_g03" @gelu16(addr: %l3_g03_addr: i4) -> (y: i4)
  %l3_g10_addr = comb.add %u10, %negeight : i4
  %l3_g10_g = hw.instance "l3_g10" @gelu16(addr: %l3_g10_addr: i4) -> (y: i4)
  %l3_g11_addr = comb.add %u11, %negeight : i4
  %l3_g11_g = hw.instance "l3_g11" @gelu16(addr: %l3_g11_addr: i4) -> (y: i4)
  %l3_g12_addr = comb.add %u12, %negeight : i4
  %l3_g12_g = hw.instance "l3_g12" @gelu16(addr: %l3_g12_addr: i4) -> (y: i4)
  %l3_g13_addr = comb.add %u13, %negeight : i4
  %l3_g13_g = hw.instance "l3_g13" @gelu16(addr: %l3_g13_addr: i4) -> (y: i4)
  %d00,%d01,%d10,%d11 = hw.instance "dn" @l3_dn(x0_0: %l3_g00_g: i4, x0_1: %l3_g01_g: i4, x0_2: %l3_g02_g: i4, x0_3: %l3_g03_g: i4, x1_0: %l3_g10_g: i4, x1_1: %l3_g11_g: i4, x1_2: %l3_g12_g: i4, x1_3: %l3_g13_g: i4) -> (y0_0: i4, y0_1: i4, y1_0: i4, y1_1: i4)
  %r200 = hw.instance "rb00" @clampAdd(a: %n100: i4, b: %d00: i4) -> (y: i4)
  %r201 = hw.instance "rb01" @clampAdd(a: %n101: i4, b: %d01: i4) -> (y: i4)
  %r210 = hw.instance "rb10" @clampAdd(a: %n110: i4, b: %d10: i4) -> (y: i4)
  %r211 = hw.instance "rb11" @clampAdd(a: %n111: i4, b: %d11: i4) -> (y: i4)
  %y00,%y01 = hw.instance "ln2a" @l3_ln2(x0: %r200: i4, x1: %r201: i4) -> (y0: i4, y1: i4)
  %y10,%y11 = hw.instance "ln2b" @l3_ln2(x0: %r210: i4, x1: %r211: i4) -> (y0: i4, y1: i4)
  hw.output %y00, %y01, %y10, %y11 : i4, i4, i4, i4
}

// ---- top: embeddings, 4 stacked layers ---------------------------------
hw.module @tinybert_toy(in %word_id0 : i2, in %word_id1 : i2,
                        in %type_id0 : i1, in %type_id1 : i1,
                        in %keep0 : i1, in %keep1 : i1,
                        out y00 : i4, out y01 : i4, out y10 : i4, out y11 : i4) {
  %pos0 = hw.constant 0 : i1
  %pos1 = hw.constant 1 : i1
  %e00,%e01 = hw.instance "emb0" @embedRow(word_id: %word_id0: i2, pos_id: %pos0: i1, type_id: %type_id0: i1) -> (h0: i4, h1: i4)
  %e10,%e11 = hw.instance "emb1" @embedRow(word_id: %word_id1: i2, pos_id: %pos1: i1, type_id: %type_id1: i1) -> (h0: i4, h1: i4)
  %x1_00,%x1_01,%x1_10,%x1_11 = hw.instance "layer0" @l0(x00: %e00: i4, x01: %e01: i4, x10: %e10: i4, x11: %e11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  %x2_00,%x2_01,%x2_10,%x2_11 = hw.instance "layer1" @l1(x00: %x1_00: i4, x01: %x1_01: i4, x10: %x1_10: i4, x11: %x1_11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  %x3_00,%x3_01,%x3_10,%x3_11 = hw.instance "layer2" @l2(x00: %x2_00: i4, x01: %x2_01: i4, x10: %x2_10: i4, x11: %x2_11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  %x4_00,%x4_01,%x4_10,%x4_11 = hw.instance "layer3" @l3(x00: %x3_00: i4, x01: %x3_01: i4, x10: %x3_10: i4, x11: %x3_11: i4, keep0: %keep0: i1, keep1: %keep1: i1) -> (y00: i4, y01: i4, y10: i4, y11: i4)
  hw.output %x4_00, %x4_01, %x4_10, %x4_11 : i4, i4, i4, i4
}
