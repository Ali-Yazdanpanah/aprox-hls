# usage: vivado -mode batch -source flow2.tcl -tclargs <verilog-dir> <top> <period_ns> <clock-port> <outdir>
# Same flow as examples/synth/flow.tcl, for a directory of Verilog files and a named clock port.
set dir [lindex $argv 0]; set top [lindex $argv 1]; set period [lindex $argv 2]
set clkport [lindex $argv 3]; set out [lindex $argv 4]
set part xcku5p-ffvb676-2-e
file mkdir $out
set f [open $out/clk.xdc w]; puts $f "create_clock -period $period -name clk \[get_ports $clkport\]"; close $f
foreach v [glob $dir/*.v] { read_verilog $v }
read_xdc -mode out_of_context $out/clk.xdc
synth_design -top $top -part $part -mode out_of_context
opt_design
place_design
route_design
report_utilization -file $out/util_route.rpt
report_timing_summary -file $out/timing.rpt -max_paths 1
report_timing -file $out/path.rpt -max_paths 1 -sort_by slack
puts "FLOW_DONE $top"
