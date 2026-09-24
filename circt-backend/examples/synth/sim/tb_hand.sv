// Testbench: the hand-written Calyx dot26 (streamed operands: a, b = element `step`).
// Latency = clock edges from the first one with `go` high to the first one that
// sees `done` high. Data: a[k] = k+1, b[k] = 2k-3.
`timescale 1ns/1ps
module tb;
  reg clk = 0; always #2 clk = ~clk;
  reg reset = 1, go = 0;
  reg [31:0] A [0:25], B [0:25];
  wire [4:0] step; wire [31:0] result; wire done;
  wire [31:0] a = A[step], b = B[step];
  dot26 dut(.a(a), .b(b), .go(go), .clk(clk), .reset(reset), .result(result), .step(step), .done(done));
  integer k, cycles, expected;
  initial begin
    expected = 0;
    for (k = 0; k < 26; k = k + 1) begin A[k] = k + 1; B[k] = 2 * k - 3; expected = expected + (k + 1) * (2 * k - 3); end
    repeat (4) @(posedge clk); reset <= 0; @(posedge clk);
    go <= 1; cycles = 0;
    @(posedge clk);                      // edge 0: go sampled high
    while (!done && cycles < 5000) begin @(posedge clk); cycles = cycles + 1; end
    $display("RESULT hand      cycles=%0d  result=%0d expected=%0d  %s", cycles, $signed(result), expected, ($signed(result) == expected && cycles < 5000) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
