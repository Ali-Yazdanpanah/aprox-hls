`timescale 1ns/1ps
module tb;
  reg clk = 0; always #2 clk = ~clk;
  reg reset = 1, go = 0;
  reg [31:0] A [0:25], B [0:25];
  wire [4:0] step; wire [31:0] result; wire done;
  wire [31:0] a = A[step], b = B[step];
  dot26 dut(.a(a), .b(b), .go(go), .clk(clk), .reset(reset), .result(result), .step(step), .done(done));
  integer k, cycles;
  initial begin
    for (k = 0; k < 26; k = k + 1) begin A[k] = k + 1; B[k] = 2 * k - 3; end
    repeat (4) @(posedge clk); reset <= 0; @(posedge clk);
    go <= 1; cycles = 0;
    @(posedge clk);
    while (!done && cycles < 22) begin
      @(posedge clk); cycles = cycles + 1;
      $display("cycle %0d: state=%s", cycles, dut.controller.state_reg.name());
    end
    $finish;
  end
endmodule
