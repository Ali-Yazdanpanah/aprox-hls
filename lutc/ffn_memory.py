"""BRAM-resident weights connected to the streamed FFN compute core.

The compute core consumes one activation and weight chunk per cycle. In the
port-only experiments both arrive combinationally. Real block RAM is
synchronous, so this wrapper requests chunk *i*, registers the matching
activation chunk, and starts the core one cycle later when the ROM word appears.
Both arithmetic and table styles use this exact wrapper and exact ROM modules.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.ffn_streaming import StreamingFfnSpec, streaming_ffn_mlir
from lutc.memory import render_sync_rom, weight_rom
from lutc.verilog import emit_verilog

__all__ = ["BramBackedFfn", "bram_backed_ffn_sv"]


@dataclass(frozen=True)
class BramBackedFfn:
    """Generated RTL and interface metadata for one resident-weight FFN tile."""

    sv: str
    top: str
    cycles: int
    up_bram_word_bits: int
    down_bram_word_bits: int


def bram_backed_ffn_sv(spec: StreamingFfnSpec) -> BramBackedFfn:
    """Wrap the existing streamed FFN in two synchronous weight ROMs.

    The first implementation intentionally supports the serial controller only.
    The overlapped controller needs independent vector-valid tracking and is a
    later scheduling candidate, not a flag to guess through here.
    """
    if spec.pipelined:
        raise ValueError("BRAM-backed pipelined FFN scheduling is not implemented yet")

    up = weight_rom(spec.up, spec.up_chunk, f"{spec.name}_up_rom")
    down = weight_rom(spec.down, spec.down_chunk, f"{spec.name}_down_rom")
    core = emit_verilog(streaming_ffn_mlir(spec))
    top = f"{spec.name}_bram"
    cw = spec.counter_bits
    up_aw = up.address_bits
    down_aw = down.address_bits

    wrapper = f"""
// BRAM-backed shell: request at t, weight and activation reach the core at t+1.
module {top} (
  input  wire clk,
  input  wire [{spec.full_in_bits - 1}:0] addr,
  input  wire start,
  output wire [{spec.out_bits - 1}:0] y
);
  localparam integer UP_CYCLES = {spec.up_cycles};
  localparam integer CHUNK_BITS = {spec.chunk_in_bits};

  reg [{cw - 1}:0] request_counter;
  wire [{cw - 1}:0] request_index = start ? {cw}'d0 : request_counter;
  wire request_up = request_index < UP_CYCLES;
  wire [{up_aw - 1}:0] up_rom_addr = request_up
      ? request_index[{up_aw - 1}:0] : {up_aw}'d{spec.up_cycles - 1};
  wire [{down_aw - 1}:0] down_rom_addr = request_up
      ? {down_aw}'d0 : request_index - UP_CYCLES;

  wire [{up.width - 1}:0] up_weight;
  wire [{down.width - 1}:0] down_weight;
  {up.name} up_storage (
    .clk(clk), .en(1'b1), .addr(up_rom_addr), .data(up_weight)
  );
  {down.name} down_storage (
    .clk(clk), .en(1'b1), .addr(down_rom_addr), .data(down_weight)
  );

  reg [{spec.chunk_in_bits - 1}:0] activation_chunk;
  reg core_start;
  always @(posedge clk) begin
    request_counter <= request_index + 1'b1;
    core_start <= start;
    if (request_up)
      activation_chunk <= addr[request_index * CHUNK_BITS +: CHUNK_BITS];
  end

  {spec.name} compute (
    .clk(clk),
    .addr(activation_chunk),
    .wup(up_weight),
    .wdn(down_weight),
    .start(core_start),
    .y(y)
  );
endmodule
"""
    return BramBackedFfn(
        sv="\n".join((core, render_sync_rom(up), render_sync_rom(down), wrapper)),
        top=top,
        cycles=spec.cycles + 1,
        up_bram_word_bits=up.width,
        down_bram_word_bits=down.width,
    )
