"""Extends interp_hw.py (this session's existing bit-exact hw/comb interpreter)
with comb.mul, arbitrary comb.icmp predicates, and multi-result hw.instance /
hw.output. Also evaluates by LAZY RECURSION over each definition rather than a
top-to-bottom scan: hw.module bodies are graph regions (CIRCT lets a value be
used before its defining line, as our own generated LUT/mac text does), so a
plain sequential interpreter is unsound here.

Evaluates the REAL hand-written MLIR text, not a re-derivation of its design.
"""
import re, sys

def mask(w): return (1 << w) - 1
def sext(v, w):
    v &= mask(w)
    if v >> (w - 1): v -= (1 << w)
    return v

PREDS = {
    "eq": lambda a, b, w: a == b, "ne": lambda a, b, w: a != b,
    "slt": lambda a, b, w: sext(a, w) < sext(b, w), "sle": lambda a, b, w: sext(a, w) <= sext(b, w),
    "sgt": lambda a, b, w: sext(a, w) > sext(b, w), "sge": lambda a, b, w: sext(a, w) >= sext(b, w),
    "ult": lambda a, b, w: a < b, "ule": lambda a, b, w: a <= b,
    "ugt": lambda a, b, w: a > b, "uge": lambda a, b, w: a >= b,
}


def split_top(s):
    """Split on commas not nested inside (), <> or []."""
    depth, cur, toks = 0, "", []
    for ch in s + ",":
        if ch == ',' and depth == 0:
            toks.append(cur.strip()); cur = ""
        else:
            if ch in "<([": depth += 1
            if ch in ">)]": depth -= 1
            cur += ch
    return [t for t in toks if t]


class Module:
    def __init__(self, name, in_ports, out_ports):
        self.name, self.in_ports, self.out_ports = name, in_ports, out_ports
        self.defs = {}       # result name -> def line (str)
        self.out_line = None


def parse(text):
    modules = {}
    cur = None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r'\s*hw\.module @\w+\(', line) and not line.rstrip().endswith('{'):
            joined = line
            while not joined.rstrip().endswith('{'):
                i += 1
                joined += " " + lines[i].strip()
            line = joined
        m = re.match(r'\s*hw\.module @(\w+)\((.*)\)\s*\{', line)
        if m:
            name, ports = m.groups()
            ins, outs = [], []
            for p in split_top(ports):
                pm = re.match(r'(in|out) %?(\w+) : i(\d+)', p.strip())
                if not pm: continue
                d, pname, w = pm.groups()
                (ins if d == 'in' else outs).append((pname, int(w)))
            cur = Module(name, ins, outs)
            i += 1
            continue
        if line.strip() == '}':
            if cur: modules[cur.name] = cur; cur = None
            i += 1
            continue
        if cur is not None:
            s = line.strip()
            if s and not s.startswith('//'):
                if s.startswith('hw.output'):
                    cur.out_line = s
                else:
                    lhs = s.split('=', 1)[0].strip()
                    for name_r in [t.strip() for t in lhs.split(',')]:
                        cur.defs[name_r] = s
        i += 1
    return modules


def eval_module(modules, name, in_values):
    mod = modules[name]
    env = {}
    for (pname, w), val in zip(mod.in_ports, in_values):
        env['%' + pname] = (val & mask(w), w)
    instance_cache = {}   # id(def-line-string) -> computed tuple of (val,width)

    def value_of(tok):
        tok = tok.strip()
        if tok in env:
            return env[tok]
        line = mod.defs[tok]

        m = re.match(r'%[\w.-]+ = hw\.constant (-?\d+) : i(\d+)$', line)
        if m:
            v, w = m.groups(); r = (int(v) & mask(int(w)), int(w)); env[tok] = r; return r

        m = re.match(r'%[\w.-]+ = comb\.extract (%[\w.-]+) from (\d+) : \(i\d+\) -> i(\d+)', line)
        if m:
            src, lo, w = m.groups(); sv, _ = value_of(src)
            r = ((sv >> int(lo)) & mask(int(w)), int(w)); env[tok] = r; return r

        m = re.match(r'%[\w.-]+ = comb\.replicate (%[\w.-]+) : \(i(\d+)\) -> i(\d+)', line)
        if m:
            src, sw, w = m.groups(); sv, _ = value_of(src)
            n = int(w) // int(sw); v = 0
            for k in range(n): v |= sv << (k * int(sw))
            r = (v, int(w)); env[tok] = r; return r

        m = re.match(r'%[\w.-]+ = comb\.concat (.+) : (.+)', line)
        if m:
            argstr, _ = m.groups()
            args = split_top(argstr)
            v, shift = 0, 0
            for a in reversed(args):
                av, aw = value_of(a); v |= (av & mask(aw)) << shift; shift += aw
            r = (v, shift); env[tok] = r; return r

        m = re.match(r'%[\w.-]+ = comb\.(sub|add|mul) (%[\w.-]+), (%[\w.-]+) : i(\d+)', line)
        if m:
            op, a, b, w = m.groups(); w = int(w)
            av, _ = value_of(a); bv, _ = value_of(b)
            v = {"sub": av - bv, "add": av + bv, "mul": av * bv}[op] & mask(w)
            r = (v, w); env[tok] = r; return r

        m = re.match(r'%[\w.-]+ = comb\.icmp (\w+) (%[\w.-]+), (%[\w.-]+) : i(\d+)', line)
        if m:
            pred, a, b, w = m.groups(); w = int(w)
            av, _ = value_of(a); bv, _ = value_of(b)
            r = (1 if PREDS[pred](av, bv, w) else 0, 1); env[tok] = r; return r

        m = re.match(r'%[\w.-]+ = comb\.mux (%[\w.-]+), (%[\w.-]+), (%[\w.-]+) : i(\d+)', line)
        if m:
            c, t, f, w = m.groups(); cv, _ = value_of(c); tv, _ = value_of(t); fv, _ = value_of(f)
            r = (tv if cv else fv, int(w)); env[tok] = r; return r

        m = re.match(r'([\w.%,\s-]+) = hw\.instance "[\w.]+" @(\w+)\((.+)\) -> \((.+)\)$', line)
        if m:
            if id(line) in instance_cache:
                rv = instance_cache[id(line)]
            else:
                lhs, submod, argstr, retstr = m.groups()
                results = [x.strip() for x in lhs.split(',')]
                args = []
                for a in split_top(argstr):
                    _, rest = a.split(':', 1)
                    val = rest.strip().rsplit(':', 1)[0].strip()
                    args.append(value_of(val)[0])
                rets = split_top(retstr)
                widths = [int(re.search(r'i(\d+)$', p).group(1)) for p in rets]
                rv0 = eval_module(modules, submod, args)
                if not isinstance(rv0, tuple): rv0 = (rv0,)
                rv = tuple((v & mask(w), w) for v, w in zip(rv0, widths))
                instance_cache[id(line)] = rv
                for name_r, val_w in zip(results, rv):
                    env[name_r] = val_w
            return env[tok]

        raise ValueError(f"[{mod.name}] unhandled def of {tok!r}: {line!r}")

    m = re.match(r'hw\.output (.+) : (.+)', mod.out_line)
    vals_s, _ = m.groups()
    out_vals = tuple(value_of(v)[0] for v in split_top(vals_s))
    return out_vals if len(out_vals) > 1 else out_vals[0]


if __name__ == '__main__':
    text = open(sys.argv[1]).read()
    modules = parse(text)
    top = sys.argv[2]
    args = [int(a, 0) for a in sys.argv[3:]]
    print("y =", eval_module(modules, top, args))
