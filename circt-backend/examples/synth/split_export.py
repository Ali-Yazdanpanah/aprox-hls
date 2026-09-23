"""Split circt-opt's single-stream --export-verilog output into the real files: the
main SystemVerilog, and the files it `include`s (each introduced by a marker line)."""
import re, sys
raw, main_out, typedefs_out = sys.argv[1:4]
lines = open(raw).read().split("\n")
markers = [i for i, l in enumerate(lines) if re.match(r'// -+ 8< -+ FILE "(.+)" -+ 8< -+', l)]
dump = next(i for i, l in enumerate(lines) if l.startswith("module attributes") or l.startswith("module {"))
assert markers and markers[0] < dump, "expected one included file before the MLIR dump"
name = re.match(r'// -+ 8< -+ FILE "(.+)"', lines[markers[0]]).group(1)
main = "\n".join(lines[:markers[0]]).rstrip("\n") + "\n"
inc = "\n".join(lines[markers[0] + 1:dump]).strip("\n") + "\n"
open(main_out, "w").write(main); open(typedefs_out, "w").write(inc)
print(f"{main_out}: {main.count(chr(10))} lines; {typedefs_out} ({name}): {inc.count(chr(10))} lines; MLIR dump dropped")
