// tb_afb.sv - self-checking test for afb.sv: both modes, three shifts, latency of two cycles
// Hand-computed values first, then a sweep against a model that uses the interval table of the paper
// (slopes 1/4, 3/16, 1/8, 1/16, 1/32, 1/64, 0), not the RTL equations.
`timescale 1ns/1ps

module tb_afb;

  localparam int ACC_W = 25;

  logic                    clk       = 0;
  logic                    rst_n     = 0;
  logic                    in_valid  = 0;
  logic signed [ACC_W-1:0] in_data   = '0;
  logic        [3:0]       shift     = 4'd9;
  logic                    tanh_mode = 0;
  logic                    out_valid;
  logic signed [8:0]       out_data;
  int errors = 0;

  afb #(.ACC_W(ACC_W)) dut (.*);

  always #10 clk = ~clk;

  function automatic int sigmoid_model(input int z);       // z in Q3.4, result 0 .. 128
    int a, m, s;
    a = (z < 0) ? -z : z;
    m = a * 64;
    if      (a < 11) s = (m / 4            +  64 * 8) / 8;
    else if (a < 24) s = (m / 8 + m / 16   +  69 * 8) / 8;
    else if (a < 36) s = (m / 8            +  80 * 8) / 8;
    else if (a < 48) s = (m / 16           +  98 * 8) / 8;
    else if (a < 64) s = (m / 32           + 110 * 8) / 8;
    else if (a < 80) s = (m / 64           + 118 * 8) / 8;
    else             s = 128;
    return (z < 0) ? 128 - s : s;
  endfunction

  function automatic int model(input int a, input int s, input bit t);
    int q;
    q = (a + (1 << (s-1))) >>> s;
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    return t ? 2 * sigmoid_model(q) - 128 : sigmoid_model(q);
  endfunction

  task automatic send(input string name, input int sum, input int s, input bit t, input int expected);
    in_valid = 1; in_data = ACC_W'(sum); shift = 4'(s); tanh_mode = t;
    @(posedge clk); #1;
    in_valid = 0; in_data = '0; shift = 4'd1; tanh_mode = !t;   // must not disturb the sum inside
    if (out_valid !== 1'b0) begin $display("FAIL  %-24s out_valid one cycle too early", name); errors++; end
    @(posedge clk); #1;
    if (out_valid !== 1'b1 || out_data !== 9'(expected)) begin
      $display("FAIL  %-24s sum=%0d shift=%0d tanh=%0b: out_valid=%0b out=%0d, expected 1 and %0d",
               name, sum, s, t, out_valid, out_data, expected);
      errors++;
    end
    else $display("ok    %-24s sum=%0d shift=%0d tanh=%0b -> %0d", name, sum, s, t, out_data);
  endtask

  task automatic sweep(input int s, input bit t);
    int n, bad, e, e_prev;
    n = 0; bad = 0; e_prev = 0;
    for (int a = -70000; a <= 70000; a += 13) begin        // one sum per cycle, no gaps
      in_valid = 1; in_data = ACC_W'(a); shift = 4'(s); tanh_mode = t;
      e = model(a, s, t);
      @(posedge clk); #1;
      // now the output belongs to the sum before this one
      if (n > 0 && (out_valid !== 1'b1 || out_data !== 9'(e_prev))) begin
        if (bad == 0) $display("FAIL  sweep shift=%0d tanh=%0b sum=%0d: got %0d, expected %0d", s, t, a - 13, out_data, e_prev);
        bad++;
      end
      n++;
      e_prev = e;
    end
    in_valid = 0;
    @(posedge clk); #1;                                    // the last sum
    if (out_valid !== 1'b1 || out_data !== 9'(e_prev)) bad++;
    errors += bad;
    if (bad == 0) $display("ok    sweep shift=%0d tanh=%0b: %0d sums, one per cycle", s, t, n);
  endtask

  initial begin
    repeat (2) @(posedge clk); #1;
    if (out_valid !== 1'b0) begin $display("FAIL  reset: out_valid high"); errors++; end
    else $display("ok    reset: out_valid low");
    rst_n = 1;

    //                             sum  shift tanh  result
    send("sigmoid(0)",               0, 9, 0,   64);   // 0.5
    send("sigmoid(1)",            8192, 9, 0,   93);   // 0.7266
    send("sigmoid(-1)",          -8192, 9, 0,   35);   // 128 - 93
    send("sigmoid, clamp high", 200000, 9, 0,  128);
    send("sigmoid, clamp low", -200000, 9, 0,    0);
    send("tanh(0)",                  0, 8, 1,    0);   // 2*64 - 128
    send("tanh(0.5)",             4096, 8, 1,   58);   // 2*sigmoid(1) - 1 = 2*93 - 128
    send("tanh(-0.5)",           -4096, 8, 1,  -58);   // 2*35 - 128
    send("tanh, clamp high",    200000, 8, 1,  128);   // +1.0 needs the 9th bit
    send("tanh, clamp low",    -200000, 8, 1, -128);
    send("tanh(c = 0.5)",         2048, 7, 1,   58);   // c is Q3.12: 2048 = 0.5

    in_valid = 0; @(posedge clk); #1;
    if (out_valid !== 1'b0) begin $display("FAIL  gap: out_valid high without input"); errors++; end
    else $display("ok    gap: out_valid stays low");

    sweep(9, 0); sweep(8, 0); sweep(8, 1); sweep(7, 1);

    if (errors == 0) $display("\nPASS: afb - all checks passed\n");
    else             $display("\nFAIL: afb - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
