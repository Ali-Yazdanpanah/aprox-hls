// Testbench: a Vitis HLS dot26 (ap_ctrl_hs, RAM ports with a 1-cycle read). Latency =
// clock edges from the first with ap_start high to the first that sees ap_done high.
`timescale 1ns/1ps
module tb;
  reg ap_clk = 0; always #2 ap_clk = ~ap_clk;
  reg ap_rst = 1, ap_start = 0;
  wire ap_done, ap_idle, ap_ready, lhs_ce0, rhs_ce0, result_ap_vld;
  wire [4:0] lhs_address0, rhs_address0; wire [31:0] result;
  reg [31:0] LHS [0:25], RHS [0:25], lhs_q0, rhs_q0, captured;
  always @(posedge ap_clk) begin
    if (lhs_ce0) lhs_q0 <= LHS[lhs_address0];
    if (rhs_ce0) rhs_q0 <= RHS[rhs_address0];
    if (result_ap_vld) captured <= result;
  end
  dot26 dut(.ap_clk(ap_clk), .ap_rst(ap_rst), .ap_start(ap_start), .ap_done(ap_done), .ap_idle(ap_idle), .ap_ready(ap_ready),
            .lhs_address0(lhs_address0), .lhs_ce0(lhs_ce0), .lhs_q0(lhs_q0),
            .rhs_address0(rhs_address0), .rhs_ce0(rhs_ce0), .rhs_q0(rhs_q0),
            .result(result), .result_ap_vld(result_ap_vld));
  integer k, cycles, expected;
  initial begin
    expected = 0;
    for (k = 0; k < 26; k = k + 1) begin LHS[k] = k + 1; RHS[k] = 2 * k - 3; expected = expected + (k + 1) * (2 * k - 3); end
    repeat (4) @(posedge ap_clk); ap_rst <= 0; @(posedge ap_clk);
    ap_start <= 1; cycles = 0;
    @(posedge ap_clk);
    while (!ap_done && cycles < 5000) begin @(posedge ap_clk); cycles = cycles + 1; if (ap_ready) ap_start <= 0; end
    @(posedge ap_clk);                    // the result is captured on the edge that sees done
    $display("RESULT hls       cycles=%0d  result=%0d expected=%0d  %s", cycles, $signed(captured), expected, ($signed(captured) == expected && cycles < 5000) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
