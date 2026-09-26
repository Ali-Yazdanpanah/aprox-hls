`timescale 1ns/1ps
module tb;
  localparam K=26, N=5, R=6+300;
  reg clk=0; always #2 clk=~clk;
  reg rst=1, act_we=0, run=0; reg [4:0] act_waddr=0; reg [7:0] act_wdata=0;
  wire done; wire [N*32-1:0] y;
  dot26 dut(.clk(clk),.rst(rst),.act_we(act_we),.act_waddr(act_waddr),.act_wdata(act_wdata),.run(run),.done(done),.y(y));
  reg [7:0] ACT [0:K*R-1]; reg [N*32-1:0] EXP [0:R-1];
  integer r,e,bad,cyc,fin;
  initial begin
    $readmemh("act.hex",ACT); $readmemh("exp.hex",EXP); bad=0;
    repeat(3) @(posedge clk); rst<=0; @(posedge clk);
    for (r=0;r<R;r=r+1) begin
      for (e=0;e<K;e=e+1) begin act_we<=1; act_waddr<=e; act_wdata<=ACT[r*K+e]; @(posedge clk); end
      act_we<=0; run<=1; @(posedge clk); run<=0; cyc=0; fin=0;
      while (!fin && cyc<100) begin @(posedge clk); cyc=cyc+1; if (done) fin=1; end
      if (!fin || y !== EXP[r]) begin bad=bad+1; if (bad<3) $display("row %0d got %h exp %h fin %0d", r, y, EXP[r], fin); end
    end
    $display("RESULT rows=%0d mismatches=%0d cycles_run_to_done=%0d %s", R, bad, cyc, bad==0?"PASS":"FAIL");
    $finish;
  end
endmodule
