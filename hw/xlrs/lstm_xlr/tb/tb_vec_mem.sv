// tb_vec_mem.sv - self-checking test for vec_mem.sv: read latency of 2, write and read in the same cycle
`timescale 1ns/1ps

module tb_vec_mem;

  localparam int W = 9, DEPTH = 64, AW = 6;

  logic          clk     = 0;
  logic          wr_en   = 0;
  logic [AW-1:0] wr_addr = 0;
  logic [W-1:0]  wr_data = 0;
  logic [AW-1:0] rd_addr = 0;
  logic [W-1:0]  rd_data;
  int errors = 0;

  vec_mem #(.W(W), .DEPTH(DEPTH)) dut (.*);

  always #10 clk = ~clk;

  function automatic logic [W-1:0] val(input int k, input int round);
    return W'(k * 37 + round * 101 + 5);
  endfunction

  // Read all addresses back to back; the value of address k appears 2 clocks later.
  // If refill is set, write the values of the next round at the same time, 5 addresses behind the read.
  task automatic read_all(input string name, input int round, input bit refill);
    int bad;
    bad = 0;
    for (int t = 0; t < DEPTH + 6; t++) begin
      rd_addr = (t < DEPTH) ? AW'(t) : '0;
      wr_en   = refill && (t >= 5) && (t < DEPTH + 5);
      wr_addr = AW'(t - 5);
      wr_data = val(t - 5, round + 1);
      @(posedge clk); #1;
      if (t >= 1 && t <= DEPTH && rd_data !== val(t - 1, round)) begin
        if (bad == 0) $display("FAIL  %s: address %0d gave %0d, expected %0d", name, t - 1, rd_data, val(t - 1, round));
        bad++;
      end
    end
    wr_en = 0;
    errors += bad;
    if (bad == 0) $display("ok    %s: %0d values, latency 2", name, DEPTH);
  endtask

  initial begin
    @(posedge clk); #1;
    for (int k = 0; k < DEPTH; k++) begin
      wr_en = 1; wr_addr = AW'(k); wr_data = val(k, 0);
      @(posedge clk); #1;
    end
    wr_en = 0;
    read_all("read after fill", 0, 0);
    read_all("read while refilling behind", 0, 1);   // how c is updated in place
    read_all("read the new values", 1, 0);

    if (errors == 0) $display("\nPASS: vec_mem - all checks passed\n");
    else             $display("\nFAIL: vec_mem - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
