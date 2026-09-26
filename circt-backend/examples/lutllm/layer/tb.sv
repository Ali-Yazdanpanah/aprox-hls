`timescale 1ns/1ps
// Drives the engine with rows of layer_torch.py and compares with PyTorch's eager results.
module tb;
  localparam G=4, T=2, R=64;   // groups, tiles (4 outputs, 2 per tile), rows
  reg clk=0; always #2 clk=~clk;
  reg rst=1, act_we=0, run=0; reg [1:0] act_waddr=0; reg [15:0] act_wdata=0;
  wire done; wire [31:0] y; wire y_tile;
  layer dut(.clk(clk),.rst(rst),.act_we(act_we),.act_waddr(act_waddr),.act_wdata(act_wdata),.run(run),.done(done),.y_tile(y_tile),.y(y));
  reg [15:0] ACT [0:R*G-1]; reg [63:0] EXP [0:R-1];
  integer r,g,t,bad,cyc;
  reg [63:0] got;
  initial begin
    $readmemh("act.hex",ACT); $readmemh("exp.hex",EXP); bad=0;
    repeat(3) @(posedge clk); rst<=0; @(posedge clk);
    for (r=0;r<R;r=r+1) begin
      for (g=0;g<G;g=g+1) begin act_we<=1; act_waddr<=g; act_wdata<=ACT[r*G+g]; @(posedge clk); end
      act_we<=0; run<=1; @(posedge clk); run<=0; t=0; cyc=0;
      while (t<T && cyc<1000) begin @(posedge clk); cyc=cyc+1;
        if (done) begin got[t*32 +: 32] = y; t=t+1; end end
      if (t!==T || got !== EXP[r]) begin bad=bad+1; if (bad<3) $display("row %0d got %h exp %h", r, got, EXP[r]); end
    end
    $display("RESULT rows=%0d mismatches=%0d %s", R, bad, bad==0?"PASS":"FAIL");
    $finish;
  end
endmodule
