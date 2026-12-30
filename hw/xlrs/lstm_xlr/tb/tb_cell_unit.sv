// tb_cell_unit.sv - self-checking test for cell_unit.sv
// Hand-computed cases (rounding, clamp), then 4,000 random elements, one per cycle, in a random mix of
// c updates and h computations, against the formulas of spec section 3.
`timescale 1ns/1ps

module tb_cell_unit;

  logic               clk      = 0;
  logic               rst_n    = 0;
  logic               in_valid = 0;
  logic               op_h     = 0;
  logic        [7:0]  f = 0, i = 0, o = 0;
  logic signed [15:0] c  = 0;
  logic signed [8:0]  gt = 0;
  logic               c_valid, h_valid;
  logic signed [15:0] c_new;
  logic signed [8:0]  h_new;
  int errors = 0;

  cell_unit dut (.*);

  always #10 clk = ~clk;

  function automatic int model_c(input int fv, input int cv, input int iv, input int gv);
    int s;
    s = ((fv * cv + 64) >>> 7) + ((iv * gv + 2) >>> 2);
    if (s >  32767) s =  32767;
    if (s < -32767) s = -32767;
    return s;
  endfunction

  function automatic int model_h(input int ov, input int tv);
    return (ov * tv + 64) >>> 7;
  endfunction

  task automatic drive(input bit h, input int fv, input int iv, input int ov, input int cv, input int gv);
    in_valid = 1; op_h = h; f = 8'(fv); i = 8'(iv); o = 8'(ov); c = 16'(cv); gt = 9'(gv);
  endtask

  // One element alone: the answer must come exactly 2 clocks later
  task automatic one(input string name, input bit h, input int fv, input int iv, input int ov,
                     input int cv, input int gv, input int expected);
    logic good;
    drive(h, fv, iv, ov, cv, gv);
    @(posedge clk); #1;
    in_valid = 0;
    good = !c_valid && !h_valid;                      // nothing after 1 clock
    @(posedge clk); #1;
    good = good && (h ? (h_valid && !c_valid && h_new === 9'(expected))
                      : (c_valid && !h_valid && c_new === 16'(expected)));
    if (!good) begin
      $display("FAIL  %-26s c_valid=%0b c_new=%0d h_valid=%0b h_new=%0d, expected %0d",
               name, c_valid, c_new, h_valid, h_new, expected);
      errors++;
    end
    else $display("ok    %-26s = %0d", name, expected);
  endtask

  localparam int N = 4000;
  bit exp_h [N];
  int exp_v [N];

  initial begin
    int bad, fv, iv, ov, cv, gv;
    repeat (2) @(posedge clk); #1;
    rst_n = 1;

    //                             h    f    i    o       c     g    expected
    one("keep all of c",           0, 128,   0,   0,  12345,  100,   12345);  // f = 1, i = 0
    one("forget, take g = 1",      0,   0, 128,   0,  12345,  128,    4096);  // 1.0 in Q3.12
    one("forget, take g = -1",     0,   0, 128,   0,  12345, -128,   -4096);
    one("half of c, rounds up",    0,  64,   0,   0,      1,    0,       1);  // (64 + 64) >>> 7
    one("half of -1, rounds to 0", 0,  64,   0,   0,     -1,    0,       0);  // (-64 + 64) >>> 7
    one("i*g rounds up",           0,   0,   1,   0,      0,    2,       1);  // (2 + 2) >>> 2
    one("i*g = -3 -> -1",          0,   0,   1,   0,      0,   -3,      -1);  // (-3 + 2) >>> 2
    one("clamp high",              0, 128, 128,   0,  32767,  128,   32767);
    one("clamp low",               0, 128, 128,   0, -32767, -128,  -32767);
    one("-32768 -> -32767",        0, 128,   1,   0, -32767,   -3,  -32767);  // -32767 - 1: just past the limit
    one("+32768 -> +32767",        0, 128,   1,   0,  32767,    2,   32767);  //  32767 + 1
    one("h = tanh",                1,   0,   0, 128,      0, -128,    -128);
    one("h = +1.0",                1,   0,   0, 128,      0,  128,     128);
    one("h rounds",                1,   0,   0,  64,      0,   -1,       0);  // (-64 + 64) >>> 7
    one("h uses o, not i",         1,   0, 128,   0,      0,  128,       0);

    // Random mix, one element per cycle. Half of the c values are close to the clamp.
    bad = 0;
    for (int n = 0; n < N + 2; n++) begin
      if (n < N) begin
        fv = $urandom_range(128); iv = $urandom_range(128); ov = $urandom_range(128);
        gv = int'($urandom_range(256)) - 128;
        cv = int'($urandom_range(65534)) - 32767;
        if (n % 2 == 1) begin fv = 120 + int'($urandom_range(8)); cv = (cv < 0) ? -32767 + (-cv) / 16 : 32767 - cv / 16; end
        exp_h[n] = ($urandom_range(3) == 0);
        exp_v[n] = exp_h[n] ? model_h(ov, gv) : model_c(fv, cv, iv, gv);
        drive(exp_h[n], fv, iv, ov, cv, gv);
      end
      else in_valid = 0;
      @(posedge clk); #1;
      if (n >= 1 && n <= N) begin                     // element n-1 comes out now
        if (h_valid !== exp_h[n-1] || c_valid !== !exp_h[n-1] ||
            (exp_h[n-1] ? (h_new !== 9'(exp_v[n-1])) : (c_new !== 16'(exp_v[n-1])))) begin
          if (bad == 0) $display("FAIL  random element %0d: c_new=%0d h_new=%0d, expected %0d", n-1, c_new, h_new, exp_v[n-1]);
          bad++;
        end
      end
    end
    errors += bad;
    if (bad == 0) $display("ok    %0d random elements, one per cycle", N);

    if (errors == 0) $display("\nPASS: cell_unit - all checks passed\n");
    else             $display("\nFAIL: cell_unit - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
