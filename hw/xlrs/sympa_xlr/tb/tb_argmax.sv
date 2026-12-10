// tb_argmax.sv - deterministic self-checking test for argmax.sv (10 logits of 25 bits)
// Each test sends 10 hand-picked logits and checks the index one cycle after the last one.
// Covers: maximum at index 9 and at index 0, all equal, ties (lowest index wins), all negative,
// the 25-bit extremes, gaps between logits, and two sets back to back.
`timescale 1ns/1ps

module tb_argmax;

  localparam int ACC_W = 25;
  localparam int N_OUT = 10;

  logic                    clk      = 0;
  logic                    rst_n    = 0;
  logic                    in_valid = 0;
  logic signed [ACC_W-1:0] in_data  = '0;
  logic                    out_valid;
  logic [7:0]              out_idx;

  int errors = 0;
  int pulses = 0;                             // how many times out_valid was high
  int sets   = 0;                             // how many sets were sent

  argmax #(.ACC_W(ACC_W), .N_OUT(N_OUT)) dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  always @(posedge clk) if (out_valid) pulses++;

  // Send one set of 10 logits; with_gaps = 1 puts an idle cycle before every logit.
  // Two calls in a row send the sets back to back (no idle cycle between them).
  task automatic send_set(input string name, input int v [N_OUT], input bit with_gaps, input int expected);
    for (int k = 0; k < N_OUT; k++) begin
      if (with_gaps) begin
        in_valid = 0;
        @(posedge clk); #1;
      end
      in_valid = 1;
      in_data  = ACC_W'(v[k]);
      @(posedge clk); #1;
    end
    in_valid = 0;
    sets++;
    if (out_valid !== 1'b1 || out_idx !== 8'(expected)) begin
      $display("FAIL  %-34s out_valid=%0b out_idx=%0d, expected 1 and %0d", name, out_valid, out_idx, expected);
      errors++;
    end
    else $display("ok    %-34s -> index %0d", name, out_idx);
  endtask

  initial begin
    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    if (out_valid !== 1'b0) begin $display("FAIL  reset: out_valid high"); errors++; end
    else $display("ok    reset: out_valid low");

    send_set("T1 max at the last index",
             '{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000}, 1'b0, 9);
    send_set("T2 max at index 0",
             '{500, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 1'b0, 0);
    send_set("T3 all equal -> lowest index",
             '{7, 7, 7, 7, 7, 7, 7, 7, 7, 7}, 1'b0, 0);
    send_set("T4 tie at 3 and 7 -> 3",
             '{1, 2, 3, 50, 4, 5, 6, 50, 7, 8}, 1'b0, 3);
    send_set("T5 all negative, max -5 at 6",
             '{-100, -90, -80, -70, -60, -50, -5, -40, -30, -20}, 1'b0, 6);
    send_set("T6 25-bit extremes, tie at 4 and 7",
             '{-16777216, 0, -1, 5, 16777215, 16777214, -16777216, 16777215, 3, 2}, 1'b0, 4);
    send_set("T7 = T4 with gaps",
             '{1, 2, 3, 50, 4, 5, 6, 50, 7, 8}, 1'b1, 3);

    // T8: two sets back to back - the counter must restart at 0 by itself
    send_set("T8a back to back, first set",
             '{500, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 1'b0, 0);
    send_set("T8b back to back, second set",
             '{0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000}, 1'b0, 9);

    // out_valid must be a one-cycle pulse: exactly one per set, and low when idle
    @(posedge clk); #1;
    if (out_valid !== 1'b0) begin $display("FAIL  idle: out_valid still high"); errors++; end
    else $display("ok    idle: out_valid low");
    if (pulses != sets) begin
      $display("FAIL  out_valid was high %0d times for %0d sets", pulses, sets);
      errors++;
    end
    else $display("ok    out_valid pulsed exactly once per set (%0d sets)", sets);

    if (errors == 0) $display("\nPASS: argmax - all checks passed\n");
    else             $display("\nFAIL: argmax - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
