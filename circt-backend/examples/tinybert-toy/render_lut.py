# Re-implements lutc/lut.py's render_lut_module() verbatim (importing the real
# one pulls in pycde, which this venv lacks) -- the mux-tree LUT construction is
# reused exactly, not redesigned.
def render_lut_module(name, addr_bits, out_width, table):
    k, w = addr_bits, out_width
    lines, counter = [], 0
    def fresh():
        nonlocal counter; counter += 1; return f"%{name}_v{counter}"
    nodes = []
    for value in table:
        vn = fresh(); lines.append(f"  {vn} = hw.constant {value} : i{w}"); nodes.append(vn)
    bit = []
    for b in range(k):
        bn = fresh(); lines.append(f"  {bn} = comb.extract %addr from {b} : (i{k}) -> i1"); bit.append(bn)
    for b in range(k):
        nxt = []
        for i in range(0, len(nodes), 2):
            low, high = nodes[i], nodes[i+1]
            mn = fresh(); lines.append(f"  {mn} = comb.mux {bit[b]}, {high}, {low} : i{w}"); nxt.append(mn)
        nodes = nxt
    lines.append(f"  hw.output {nodes[0]} : i{w}")
    return f"hw.module @{name}(in %addr : i{k}, out y : i{w}) {{\n" + "\n".join(lines) + "\n}\n"
