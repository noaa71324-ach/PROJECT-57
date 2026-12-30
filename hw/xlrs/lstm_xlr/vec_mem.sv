// vec_mem.sv - small memory for one vector: x, h, c, f, i or o (spec section 5.3)
// One write port, one read port. Read latency is 2 clocks, the same as weight_mem,
// so a value and its weight row arrive together. No reset: block RAM cannot be reset.

module vec_mem #(
  parameter int W     = 9,                    // bits per value
  parameter int DEPTH = 64,                   // number of values
  parameter int AW    = $clog2(DEPTH)
)(
  input  logic          clk,
  input  logic          wr_en,
  input  logic [AW-1:0] wr_addr,
  input  logic [W-1:0]  wr_data,
  input  logic [AW-1:0] rd_addr,
  output logic [W-1:0]  rd_data               // appears 2 clocks after rd_addr
);

  logic [W-1:0]  mem [DEPTH];
  logic [AW-1:0] rd_addr_q;

  always_ff @(posedge clk) begin
    if (wr_en) mem[wr_addr] <= wr_data;
    rd_addr_q <= rd_addr;                     // clock 1: register the address
    rd_data   <= mem[rd_addr_q];              // clock 2: register the data
  end

endmodule
