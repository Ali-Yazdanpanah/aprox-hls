// Testbench: the generated dot_gen (external memories). Reads are combinational; a
// write to `result` is acknowledged (result_done) one cycle later. lhs is [1x26] and
// rhs is [26x1], so lhs is indexed by addr1 and rhs by addr0.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #2 clk = ~clk;
  reg reset = 1, go = 0;
  reg [31:0] LHS [0:25], RHS [0:25], RES;
  reg result_done = 0;
  wire [31:0] lhs_write_data, rhs_write_data, result_write_data;
  wire lhs_addr0, rhs_addr1, result_addr0, result_addr1, lhs_write_en, rhs_write_en, result_write_en, done;
  wire [4:0] lhs_addr1, rhs_addr0;
  wire [31:0] lhs_read_data = LHS[lhs_addr1], rhs_read_data = RHS[rhs_addr0];
  always @(posedge clk) begin
    result_done <= result_write_en;
    if (result_write_en) RES <= result_write_data;
  end
  dot_gen dut(.lhs_read_data(lhs_read_data), .lhs_done(1'b0), .rhs_read_data(rhs_read_data), .rhs_done(1'b0),
              .result_read_data(RES), .result_done(result_done), .clk(clk), .reset(reset), .go(go),
              .lhs_write_data(lhs_write_data), .lhs_addr0(lhs_addr0), .lhs_addr1(lhs_addr1), .lhs_write_en(lhs_write_en),
              .rhs_write_data(rhs_write_data), .rhs_addr0(rhs_addr0), .rhs_addr1(rhs_addr1), .rhs_write_en(rhs_write_en),
              .result_write_data(result_write_data), .result_addr0(result_addr0), .result_addr1(result_addr1),
              .result_write_en(result_write_en), .done(done));
  integer k, cycles, expected;
  initial begin
    expected = 0;
    for (k = 0; k < 26; k = k + 1) begin LHS[k] = k + 1; RHS[k] = 2 * k - 3; expected = expected + (k + 1) * (2 * k - 3); end
    repeat (4) @(posedge clk); reset <= 0; @(posedge clk);
    go <= 1; cycles = 0;
    @(posedge clk);
    while (!done && cycles < 5000) begin @(posedge clk); cycles = cycles + 1; end
    $display("RESULT generated cycles=%0d  result=%0d expected=%0d  %s", cycles, $signed(RES), expected, ($signed(RES) == expected && cycles < 5000) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
