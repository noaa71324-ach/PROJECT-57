// tb_requantize.sv - deterministic self-checking test for requantize.sv (ACC_W = 25, SHIFT = 9)
// z = clamp((acc + 256) >>> 9, -127, 127) in sign-magnitude: positive 0x00..0x7F, negative 0x81..0xFF.
// Every expected value is worked out by hand in the comment next to it.
`timescale 1ns/1ps

module tb_requantize;

  localparam int ACC_W = 25;

  logic signed [ACC_W-1:0] acc;
  logic        [7:0]       z;
  int errors = 0;

  requantize #(.ACC_W(ACC_W), .SHIFT(9)) dut (.acc(acc), .z(z));

  task automatic check(input string name, input int a, input logic [7:0] expected);
    acc = ACC_W'(a);
    #1;
    if (z !== expected) begin
      $display("FAIL  %-34s acc=%0d: got 0x%02h, expected 0x%02h", name, a, z, expected);
      errors++;
    end
    else $display("ok    %-34s acc=%0d -> z = 0x%02h", name, a, z);
  endtask

  initial begin
    // ---- small values and rounding (half rounds up) ----
    check("zero",                          0, 8'h00);   //    256 >> 9 = 0
    check("just below 0.5",              255, 8'h00);   //    511 >> 9 = 0
    check("0.5 rounds up to 1",          256, 8'h01);   //    512 >> 9 = 1
    check("1.498 -> 1",                  767, 8'h01);   //   1023 >> 9 = 1
    check("1.5 rounds up to 2",          768, 8'h02);   //   1024 >> 9 = 2
    check("-0.5 rounds up to 0",        -256, 8'h00);   //      0 >>> 9 = 0
    check("-0.502 -> -1",               -257, 8'h81);   //     -1 >>> 9 = -1   -> sign 1, |z| = 1
    check("-1.5 rounds up to -1",       -768, 8'h81);   //   -512 >>> 9 = -1
    check("-1.502 -> -2",               -769, 8'h82);   //   -513 >>> 9 = -2
    check("16 (= 1.0 in Q3.4)",         8192, 8'h10);   //   8448 >> 9 = 16
    check("-126 (not saturated)",     -64768, 8'hFE);   // -64512 >>> 9 = -126 -> 0x80 | 126
    // ---- saturation to +-127 ----
    check("127 (largest without clamp)", 65023, 8'h7F); //  65279 >> 9 = 127
    check("128 -> clamp to 127",       65280, 8'h7F);   //  65536 >> 9 = 128 -> 127
    check("-127",                     -65024, 8'hFF);   // -64768 >>> 9 = -127
    check("-128 -> clamp to -127",    -65281, 8'hFF);   // -65025 >>> 9 = -128 -> -127
    // ---- the extremes of the accumulator ----
    check("784-MAC worst case, positive", 12777471, 8'h7F);
    check("784-MAC worst case, negative", -12877824, 8'hFF);
    check("largest 25-bit value",      16777215, 8'h7F);   // acc + 256 needs 26 bits: no wrap allowed
    check("most negative 25-bit value", -16777216, 8'hFF);

    if (errors == 0) $display("\nPASS: requantize - all checks passed\n");
    else             $display("\nFAIL: requantize - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
