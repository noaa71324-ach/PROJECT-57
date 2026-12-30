// requantize.sv - accumulator -> sigmoid input (spec section 3), combinational
// z = clamp((acc + 2^(shift-1)) >>> shift, -127, 127), then sign-magnitude Q3.4:
//   z >= 0 -> {0, z},   z < 0 -> {1, -z}
// Change from the MLP design: the shift is an input (1 .. 15), because every gate has its own scale.
//
// Rounding: (acc + 2^(shift-1)) >>> shift  is the same number as  ((acc >>> (shift-1)) + 1) >>> 1.
// The second form needs only one variable shifter and a small adder.

module requantize #(
  parameter int ACC_W = 25
)(
  input  logic signed [ACC_W-1:0] acc,
  input  logic        [3:0]       shift,
  output logic        [7:0]       z           // sign-magnitude Q3.4
);

  logic        [3:0]     sh_m1;               // shift - 1
  logic signed [ACC_W-1:0] half;              // acc >>> (shift-1): one extra fraction bit
  logic signed [ACC_W:0] sum;                 // one bit wider, so + 1 can never overflow
  logic signed [ACC_W:0] q;                   // rounded value before the clamp
  logic signed [7:0]     zc;                  // clamped to -127 .. 127 (two's complement)
  logic        [7:0]     mag;                 // |zc|

  assign sh_m1 = shift - 4'd1;
  assign half  = acc >>> sh_m1;
  assign sum   = $signed({half[ACC_W-1], half}) + $signed((ACC_W+1)'(1));
  assign q     = sum >>> 1;

  always_comb begin
    if      (q >  127) zc =  8'sd127;
    else if (q < -127) zc = -8'sd127;
    else               zc = q[7:0];
  end

  assign mag = zc[7] ? 8'(-zc) : 8'(zc);
  assign z   = {zc[7], mag[6:0]};

endmodule
