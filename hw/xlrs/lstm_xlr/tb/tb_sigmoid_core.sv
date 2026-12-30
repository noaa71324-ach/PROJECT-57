// tb_sigmoid_core.sv - deterministic self-checking test for sigmoid_core.sv
// 1. Hand-computed values: 0, +-1.0, and both sides of every interval border of Table II.
// 2. All 256 inputs against a reference model written with plain comparisons (|x| >= 11, 24, ...)
//    instead of the comparator-free decoder, so a wrong decoder bit shows up.
// 3. y never decreases while x goes from 0 to 7.9375.
`timescale 1ns/1ps

module tb_sigmoid_core;

  logic [7:0] x;
  logic [7:0] y;
  int errors = 0;

  sigmoid_core dut (.x(x), .y(y));

  // Reference model. x is sign-magnitude Q3.4, so a = |x| * 16 (0 .. 127).
  // Interval borders of Table II, times 16: 0.6875 -> 11, 1.5 -> 24, 2.25 -> 36, 3 -> 48, 4 -> 64, 5 -> 80
  function automatic int ref_sigmoid(input logic [7:0] xin);
    int a, t, m, c, y_abs;
    a = xin[6:0];
    t = a * 64;                               // |x| in Q1.10
    if      (a >= 80) begin c = 128; m = 0;                end  // saturation
    else if (a >= 64) begin c = 118; m = t >> 6;           end  // slope 1/64
    else if (a >= 48) begin c = 110; m = t >> 5;           end  // slope 1/32
    else if (a >= 36) begin c =  98; m = t >> 4;           end  // slope 1/16
    else if (a >= 24) begin c =  80; m = t >> 3;           end  // slope 1/8
    else if (a >= 11) begin c =  69; m = (t >> 3) + (t >> 4); end // slope 3/16
    else              begin c =  64; m = t >> 2;           end  // slope 1/4
    y_abs = ((m + c * 8) >> 3) & 255;         // back to Q1.7
    return xin[7] ? 128 - y_abs : y_abs;      // sigmoid(-x) = 1 - sigmoid(x)
  endfunction

  task automatic check(input string name, input logic [7:0] xin, input int expected);
    x = xin;
    #1;
    if (y !== 8'(expected)) begin
      $display("FAIL  %-28s x=0x%02h: got %0d, expected %0d", name, xin, y, expected);
      errors++;
    end
    else $display("ok    %-28s x=0x%02h -> y = %0d (= %0.4f)", name, xin, y, y / 128.0);
  endtask

  initial begin
    // ---- 1. Hand-computed values (y = mx + c in Q1.10, then >> 3) ----
    check("x = 0",                 8'h00,  64);  // 0.5
    check("x = 0.5",               8'h08,  80);  // (512/4  + 512) >> 3 = 640 >> 3
    check("x = 1.0",               8'h10,  93);  // (128+64 + 552) >> 3 = 744 >> 3
    check("x = -1.0",              8'h90,  35);  // 128 - 93
    check("x = 2.5",               8'h28, 118);  // (2560/16 + 784) >> 3 = 944 >> 3
    check("x = 7.9375 (largest)",  8'h7F, 128);  // saturation: 1.0
    check("x = -7.9375",           8'hFF,   0);  // 128 - 128
    // both sides of the interval borders
    check("x = 0.625  (below 0.6875)", 8'h0A,  84);  // interval 0: (160 + 512) >> 3
    check("x = 0.6875 (border)",       8'h0B,  85);  // interval 1: (88+44 + 552) >> 3
    check("x = 1.4375 (below 1.5)",    8'h17, 103);  // interval 1: (184+92 + 552) >> 3
    check("x = 1.5    (border)",       8'h18, 104);  // interval 2: (192 + 640) >> 3
    check("x = 4.9375 (below 5)",      8'h4F, 127);  // interval 5: (79 + 944) >> 3
    check("x = 5.0    (border)",       8'h50, 128);  // interval 6: saturation

    // ---- 2. All 256 inputs against the reference model ----
    begin
      int bad;
      bad = 0;
      for (int i = 0; i < 256; i++) begin
        x = 8'(i);
        #1;
        if (y !== 8'(ref_sigmoid(8'(i)))) begin
          if (bad < 5) $display("FAIL  all inputs: x=0x%02h got %0d, expected %0d", i, y, ref_sigmoid(8'(i)));
          bad++;
        end
      end
      if (bad == 0) $display("ok    all 256 inputs equal the reference model");
      else          $display("FAIL  all 256 inputs: %0d wrong", bad);
      errors += bad;
    end

    // ---- 3. Monotonic: y(x) never goes down for x = 0 .. 127 ----
    begin
      int prev, bad;
      prev = -1;
      bad  = 0;
      for (int i = 0; i < 128; i++) begin
        x = 8'(i);
        #1;
        if (int'(y) < prev) bad++;           // int: y is unsigned, prev starts at -1
        prev = y;
      end
      if (bad == 0) $display("ok    y never decreases for x = 0 .. 7.9375");
      else          $display("FAIL  y decreases %0d time(s)", bad);
      errors += bad;
    end

    if (errors == 0) $display("\nPASS: sigmoid_core - all checks passed\n");
    else             $display("\nFAIL: sigmoid_core - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
