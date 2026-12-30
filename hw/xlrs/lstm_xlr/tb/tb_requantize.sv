// tb_requantize.sv - self-checking test for requantize.sv with a variable shift
// Hand-computed corner cases, then a sweep of every shift the design uses (7, 8, 9)
// against the formula  clamp((acc + 2^(shift-1)) >>> shift, -127, 127)  written with 64-bit integers.
`timescale 1ns/1ps

module tb_requantize;

  localparam int ACC_W = 25;

  logic signed [ACC_W-1:0] acc;
  logic        [3:0]       shift;
  logic        [7:0]       z;
  int errors = 0;

  requantize #(.ACC_W(ACC_W)) dut (.*);

  task automatic check(input string name, input int a, input int s, input logic [7:0] expected);
    acc = ACC_W'(a); shift = 4'(s);
    #1;
    if (z !== expected) begin
      $display("FAIL  %-26s acc=%0d shift=%0d: got 0x%02h, expected 0x%02h", name, a, s, z, expected);
      errors++;
    end
    else $display("ok    %-26s acc=%0d shift=%0d -> z = 0x%02h", name, a, s, z);
  endtask

  function automatic logic [7:0] model(input longint a, input int s);
    longint q;
    q = (a + (longint'(1) << (s-1))) >>> s;
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    return (q < 0) ? {1'b1, 7'(-q)} : {1'b0, 7'(q)};
  endfunction

  task automatic sweep(input int s, input int first, input int last, input int inc);
    int n, bad;
    n = 0; bad = 0;
    for (int a = first; a <= last; a += inc) begin
      acc = ACC_W'(a); shift = 4'(s);
      #1;
      n++;
      if (z !== model(longint'(a), s)) begin
        if (bad == 0) $display("FAIL  sweep shift=%0d acc=%0d: got 0x%02h, expected 0x%02h", s, a, z, model(longint'(a), s));
        bad++;
      end
    end
    errors += bad;
    if (bad == 0) $display("ok    sweep shift=%0d: %0d values from %0d to %0d", s, n, first, last);
  endtask

  initial begin
    check("zero",                    0, 9, 8'h00);
    check("just below 0.5",        255, 9, 8'h00);
    check("0.5 rounds up",         256, 9, 8'h01);
    check("-0.5 rounds up to 0",  -256, 9, 8'h00);
    check("-0.502 -> -1",         -257, 9, 8'h81);
    check("shift 8: 0.5",          128, 8, 8'h01);
    check("shift 8: -0.5",        -128, 8, 8'h00);
    check("shift 7: 0.5",           64, 7, 8'h01);
    check("same sum, shift 9",    4096, 9, 8'h08);   // one shift less doubles z (used for tanh)
    check("same sum, shift 8",    4096, 8, 8'h10);
    check("same sum, shift 7",    4096, 7, 8'h20);
    check("127, no clamp",       65023, 9, 8'h7F);
    check("128 -> clamp",        65280, 9, 8'h7F);
    check("-127",               -65024, 9, 8'hFF);
    check("-128 -> clamp",      -65281, 9, 8'hFF);
    check("largest 25-bit",   16777215, 7, 8'h7F);
    check("smallest 25-bit", -16777216, 7, 8'hFF);

    for (int s = 7; s <= 9; s++) begin
      sweep(s, -70000, 70000, 1);                    // every value around the useful range
      sweep(s, -16777216, 16777215, 9973);           // the whole 25-bit range in big steps
    end

    if (errors == 0) $display("\nPASS: requantize - all checks passed\n");
    else             $display("\nFAIL: requantize - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
