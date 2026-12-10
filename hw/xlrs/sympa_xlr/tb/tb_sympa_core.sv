// tb_sympa_core.sv - the whole network on a tiny 4-8-3 MLP (REF_TINY), every value worked out by hand
// Checks the 3 logits that come out, the class, the done / argmax_valid timing and the cycle count.
`timescale 1ns/1ps

module tb_sympa_core;

  localparam int N_IN  = 4;
  localparam int N_HID = 8;
  localparam int N_OUT = 3;
  localparam int DEPTH = 16;                  // 2 + 4 rows (layer 1) + 2 + 8 rows (layer 2) = 16
  localparam int ACC_W = 25;
  localparam int AW    = 4;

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

  int errors = 0;

  sympa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .DEPTH(DEPTH), .ACC_W(ACC_W), .SHIFT(9)) dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  // Record the logits as they come out
  int got [$];
  always @(posedge clk) if (out_valid) got.push_back($signed(out_data));

  // ---------------------------------------------------------------------------
  // The network (a row is {lane7, ..., lane0} = {unit 7, ..., unit 0})
  //
  // Layer 1 (8 hidden units x 4 inputs), hidden sum h_j = b1_j + sum_k x_k * W1[j][k]:
  //   h0 =  64*x0            h4 =  64*x3
  //   h1 = -64*x0            h5 = -8192 + 32*(x0+x1+x2+x3)
  //   h2 =  64*x1            h6 =  127*(x0+x1+x2+x3)
  //   h3 =  64*x2            h7 = -128*(x0+x1+x2+x3)
  // Then z_j = requantize(h_j) and y_j = sigmoid(z_j) (spec section 3).
  //
  // Layer 2 (3 outputs x 8 hidden), RAW:
  //   logit0 =  -5 + 3*y0 + y1 - y5
  //   logit1 =  10 + 3*y2 + y3 - y6
  //   logit2 =  20 + 3*y4 - 2*y7
  // ---------------------------------------------------------------------------
  task automatic write_row(input logic [AW-1:0] a, input logic [N_HID*8-1:0] d);
    wr_en = 1; wr_addr = a; wr_data = d;
    @(posedge clk); #1;
    wr_en = 0;
  endtask

  task automatic load_weights();
    write_row(4'd0,  64'h0000E00000000000);  // layer-1 bias high bytes (b1_5 = -8192 = 0xE000)
    write_row(4'd1,  64'h0000000000000000);  // layer-1 bias low bytes
    write_row(4'd2,  64'h807F20000000C040);  // x0: W1 = 64, -64, 0, 0, 0, 32, 127, -128
    write_row(4'd3,  64'h807F200000400000);  // x1: W1 =  0,   0, 64, 0, 0, 32, 127, -128
    write_row(4'd4,  64'h807F200040000000);  // x2: W1 =  0,   0, 0, 64, 0, 32, 127, -128
    write_row(4'd5,  64'h807F204000000000);  // x3: W1 =  0,   0, 0, 0, 64, 32, 127, -128
    write_row(4'd6,  64'h00000000000000FF);  // layer-2 bias high bytes: -5 = 0xFFFB, 10, 20
    write_row(4'd7,  64'h0000000000140AFB);  // layer-2 bias low bytes:  0xFB, 0x0A, 0x14
    write_row(4'd8,  64'h0000000000000003);  // y0: W2 = 3, 0, 0
    write_row(4'd9,  64'h0000000000000001);  // y1: W2 = 1, 0, 0
    write_row(4'd10, 64'h0000000000000300);  // y2: W2 = 0, 3, 0
    write_row(4'd11, 64'h0000000000000100);  // y3: W2 = 0, 1, 0
    write_row(4'd12, 64'h0000000000030000);  // y4: W2 = 0, 0, 3
    write_row(4'd13, 64'h00000000000000FF);  // y5: W2 = -1, 0, 0
    write_row(4'd14, 64'h000000000000FF00);  // y6: W2 = 0, -1, 0
    write_row(4'd15, 64'h0000000000FE0000);  // y7: W2 = 0, 0, -2
  endtask

  // Run one inference; with_gaps = 1 puts an idle cycle before every input.
  // edges = clock edges from the start pulse until done.
  task automatic run(input logic [7:0] xs [N_IN], input bit with_gaps, output int edges);
    got.delete();
    start = 1;
    @(posedge clk); #1;
    start = 0;
    edges = 1;
    for (int k = 0; k < N_IN; k++) begin
      if (with_gaps) begin
        in_valid = 0;
        @(posedge clk); #1; edges++;
      end
      in_valid = 1;
      in_data  = xs[k];
      while (!in_ready) begin @(posedge clk); #1; edges++; end
      @(posedge clk); #1; edges++;
    end
    in_valid = 0;
    while (!done) begin @(posedge clk); #1; edges++; end
  endtask

  // Check the logits, the class, argmax_valid and the cycle count
  task automatic check(input string name, input int l0, input int l1, input int l2,
                       input int cls, input int edges, input int exp_edges);
    int expected [3];
    expected = '{l0, l1, l2};
    if (got.size() != N_OUT) begin
      $display("FAIL  %-22s got %0d logits, expected %0d", name, got.size(), N_OUT);
      errors++;
    end
    else begin
      for (int i = 0; i < N_OUT; i++) begin
        if (got[i] != expected[i]) begin
          $display("FAIL  %-22s logit %0d: got %0d, expected %0d", name, i, got[i], expected[i]);
          errors++;
        end
        else $display("ok    %-22s logit %0d = %0d", name, i, got[i]);
      end
    end
    if (argmax_idx !== 8'(cls) || argmax_valid !== 1'b1) begin
      $display("FAIL  %-22s class: got %0d (argmax_valid=%0b), expected %0d", name, argmax_idx, argmax_valid, cls);
      errors++;
    end
    else $display("ok    %-22s class = %0d, argmax_valid with done", name, argmax_idx);
    if (edges != exp_edges || cycles != 32'(exp_edges)) begin
      $display("FAIL  %-22s cycles: counted %0d, cycles port %0d, expected %0d", name, edges, cycles, exp_edges);
      errors++;
    end
    else $display("ok    %-22s cycles = %0d", name, cycles);
  endtask

  int edges;

  initial begin
    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    if (busy !== 1'b0 || done !== 1'b0) begin $display("FAIL  reset: busy or done high"); errors++; end
    else $display("ok    reset: busy and done low");
    load_weights();

    // Test A: x = [128, 0, 0, 0]  (x0 = 1.0)
    //   h = [8192, -8192, 0, 0, 0, -4096, 16256, -16384]
    //   z = [16, -16, 0, 0, 0, -8, 32, -32] (Q3.4: 1.0, -1.0, 0, 0, 0, -0.5, 2.0, -2.0)
    //   y = [93, 35, 64, 64, 64, 48, 112, 16]
    //   logit0 = -5 + 3*93 + 35 - 48 = 261,  logit1 = 10 + 3*64 + 64 - 112 = 154,
    //   logit2 = 20 + 3*64 - 2*16 = 180  ->  class 0
    // cycles: 1 start + 2 bias + 4 inputs + 3 (drain, load) + 2 (layer-2 bias) + 8 hidden
    //         + 4 (drain, load) + 3 outputs = 27
    run('{8'd128, 8'd0, 8'd0, 8'd0}, 1'b0, edges);
    check("A x=[128,0,0,0]", 261, 154, 180, 0, edges, 27);

    // Test B: x = [0, 128, 64, 0]
    //   h = [0, 0, 8192, 4096, 0, -2048, 24384, -24576]
    //   z = [0, 0, 16, 8, 0, -4, 48, -48],  y = [64, 64, 93, 80, 64, 56, 122, 6]
    //   logit0 = -5 + 192 + 64 - 56 = 195,  logit1 = 10 + 279 + 80 - 122 = 247,
    //   logit2 = 20 + 192 - 12 = 200  ->  class 1
    run('{8'd0, 8'd128, 8'd64, 8'd0}, 1'b0, edges);
    check("B x=[0,128,64,0]", 195, 247, 200, 1, edges, 27);

    // Test C: x = [0, 0, 0, 128]
    //   h = [0, 0, 0, 0, 8192, -4096, 16256, -16384]
    //   z = [0, 0, 0, 0, 16, -8, 32, -32],  y = [64, 64, 64, 64, 93, 48, 112, 16]
    //   logit0 = -5 + 192 + 64 - 48 = 203,  logit1 = 10 + 192 + 64 - 112 = 154,
    //   logit2 = 20 + 279 - 32 = 267  ->  class 2
    run('{8'd0, 8'd0, 8'd0, 8'd128}, 1'b0, edges);
    check("C x=[0,0,0,128]", 203, 154, 267, 2, edges, 27);

    // Test D: x = 0  ->  only the biases: h5 = -8192 (z = -16, y = 35), all other y = 64
    //   logit0 = -5 + 192 + 64 - 35 = 216,  logit1 = 10 + 192 + 64 - 64 = 202,
    //   logit2 = 20 + 192 - 128 = 84  ->  class 0
    run('{8'd0, 8'd0, 8'd0, 8'd0}, 1'b0, edges);
    check("D x=[0,0,0,0]", 216, 202, 84, 0, edges, 27);

    // Test E: B again with an idle cycle before every input -> same result, 3 cycles more
    // (the first idle cycle falls while the bias loads, when in_ready is low anyway: 27 + 3 = 30)
    run('{8'd0, 8'd128, 8'd64, 8'd0}, 1'b1, edges);
    check("E = B with gaps", 195, 247, 200, 1, edges, 30);

    if (errors == 0) $display("\nPASS: sympa_core REF_TINY 4-8-3 - all checks passed\n");
    else             $display("\nFAIL: sympa_core REF_TINY - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
