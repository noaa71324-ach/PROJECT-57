// tb_sympa_core_full.sv - the whole network at its real size: 784 - 64 - 10
// Deterministic: weights and biases follow simple rules, so each logit is a short formula.
// Checks the 10 logits, the class and the cycle count (870 = spec section 7 estimate of about 875).
`timescale 1ns/1ps

module tb_sympa_core_full;

  localparam int N_IN  = 784;
  localparam int N_HID = 64;
  localparam int N_OUT = 10;
  localparam int DEPTH = 1024;                // rows used: 2 + 784 + 2 + 64 = 852
  localparam int ACC_W = 25;
  localparam int AW    = 10;
  localparam int B2    = N_IN + 2;            // 786: first layer-2 row

  logic                    clk      = 0;
  logic                    rst_n    = 0;
  logic                    wr_en    = 0;
  logic [AW-1:0]           wr_addr  = 0;
  logic [N_HID*8-1:0]      wr_data  = 0;
  logic                    start    = 0;
  logic                    busy, done;
  logic [31:0]             cycles;
  logic                    in_valid = 0;
  logic                    in_ready;
  logic [7:0]              in_data  = 0;
  logic                    out_valid;
  logic signed [ACC_W-1:0] out_data;
  logic                    argmax_valid;
  logic [7:0]              argmax_idx;

  logic [7:0] xs [N_IN];
  int errors = 0;

  sympa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .DEPTH(DEPTH), .ACC_W(ACC_W), .SHIFT(9)) dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  int got [$];
  always @(posedge clk) if (out_valid) got.push_back($signed(out_data));

  // ---------------------------------------------------------------------------
  // Rules
  //   layer 1: b1_j = 512*(j-32);  W1[j][k] = 4 if k == 10j+5, else 0
  //            -> h_j = 512*(j-32) + 4*x_(10j+5), so z_j is about j-32 (-2.0 .. 1.94 in Q3.4),
  //               one step higher when 4*x_(10j+5) >= 256 (rounding)
  //   layer 2: b2_i = -3*i;        W2[i][k] = 1 if k mod 10 == i, else 0
  //            -> logit_i = -3*i + sum of y_k over k = i, i+10, i+20, ... (k < 64)
  // The expected logits below come from these formulas with requantize and sigmoid of spec section 3.
  // ---------------------------------------------------------------------------
  task automatic write_row(input logic [AW-1:0] a, input logic [N_HID*8-1:0] d);
    wr_en = 1; wr_addr = a; wr_data = d;
    @(posedge clk); #1;
    wr_en = 0;
  endtask

  task automatic load_weights();
    logic [N_HID*8-1:0] hi, lo, row;
    logic [15:0]        b;
    // layer 1
    for (int j = 0; j < N_HID; j++) begin
      b = 16'(512*(j - 32));
      hi[8*j +: 8] = b[15:8];
      lo[8*j +: 8] = b[7:0];
    end
    write_row(AW'(0), hi);
    write_row(AW'(1), lo);
    for (int k = 0; k < N_IN; k++) begin
      for (int j = 0; j < N_HID; j++) row[8*j +: 8] = (k == 10*j + 5) ? 8'd4 : 8'd0;
      write_row(AW'(2 + k), row);
    end
    // layer 2 (lanes 10 .. 63 stay 0)
    hi = '0; lo = '0;
    for (int i = 0; i < N_OUT; i++) begin
      b = 16'(-3*i);
      hi[8*i +: 8] = b[15:8];
      lo[8*i +: 8] = b[7:0];
    end
    write_row(AW'(B2), hi);
    write_row(AW'(B2 + 1), lo);
    for (int k = 0; k < N_HID; k++) begin
      row = '0;
      for (int i = 0; i < N_OUT; i++) row[8*i +: 8] = (k % 10 == i) ? 8'd1 : 8'd0;
      write_row(AW'(B2 + 2 + k), row);
    end
  endtask

  task automatic run(output int edges);
    got.delete();
    start = 1;
    @(posedge clk); #1;
    start = 0;
    edges = 1;
    for (int k = 0; k < N_IN; k++) begin
      in_valid = 1;
      in_data  = xs[k];
      while (!in_ready) begin @(posedge clk); #1; edges++; end
      @(posedge clk); #1; edges++;
    end
    in_valid = 0;
    while (!done) begin @(posedge clk); #1; edges++; end
  endtask

  task automatic check(input string name, input int expected [N_OUT], input int cls, input int edges);
    int bad = 0;
    if (got.size() != N_OUT) begin
      $display("FAIL  %-20s got %0d logits, expected %0d", name, got.size(), N_OUT);
      errors++;
      return;
    end
    for (int i = 0; i < N_OUT; i++) begin
      if (got[i] != expected[i]) begin
        $display("FAIL  %-20s logit %0d: got %0d, expected %0d", name, i, got[i], expected[i]);
        bad++;
      end
    end
    if (bad == 0) $display("ok    %-20s all 10 logits equal: %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d", name,
                           got[0], got[1], got[2], got[3], got[4], got[5], got[6], got[7], got[8], got[9]);
    errors += bad;
    if (argmax_idx !== 8'(cls) || argmax_valid !== 1'b1) begin
      $display("FAIL  %-20s class: got %0d, expected %0d", name, argmax_idx, cls);
      errors++;
    end
    else $display("ok    %-20s class = %0d", name, argmax_idx);
    // 1 start + 2 bias + 784 inputs + 3 + 2 + 64 hidden + 4 + 10 outputs = 870
    if (edges != 870 || cycles != 32'd870) begin
      $display("FAIL  %-20s cycles: counted %0d, cycles port %0d, expected 870", name, edges, cycles);
      errors++;
    end
    else $display("ok    %-20s cycles = %0d", name, cycles);
  endtask

  int edges;

  initial begin
    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    load_weights();

    // Test 1: x_k = k mod 128
    foreach (xs[k]) xs[k] = 8'(k % 128);
    run(edges);
    check("T1 x = k mod 128", '{433, 438, 449, 454, 349, 357, 361, 368, 372, 380}, 3, edges);

    // Test 2: all inputs 0  ->  h_j = b1_j exactly, z_j = j - 32
    foreach (xs[k]) xs[k] = 8'd0;
    run(edges);
    check("T2 x = 0", '{427, 435, 442, 449, 345, 351, 357, 363, 369, 375}, 3, edges);

    // Test 3: all inputs 128  ->  h_j = 512*(j-32) + 512, z_j = j - 31
    foreach (xs[k]) xs[k] = 8'd128;
    run(edges);
    check("T3 x = 128", '{438, 445, 452, 460, 354, 360, 366, 372, 378, 384}, 3, edges);

    if (errors == 0) $display("\nPASS: sympa_core full size (784-64-10) - all checks passed\n");
    else             $display("\nFAIL: sympa_core full size - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
