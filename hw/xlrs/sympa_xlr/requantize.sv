// requantize.sv - accumulator -> sigmoid input (spec sections 3 and 6.4), combinational
// z = clamp((acc + 2^(SHIFT-1)) >>> SHIFT, -127, 127), then sign-magnitude Q3.4:
//   z >= 0 -> {0, z},   z < 0 -> {1, -z}
// Adding 2^(SHIFT-1) before the arithmetic shift rounds half up (for SHIFT = 9: +256, then / 512).

module requantize #(
  parameter int ACC_W = 25,                   // accumulator width
  parameter int SHIFT = 9                     // 7 + F - 4 with F = 6 (spec section 3)
)(
  input  logic signed [ACC_W-1:0] acc,
  output logic        [7:0]       z           // sign-magnitude Q3.4
);

  logic signed [ACC_W:0] sum;                 // one bit wider, so acc + 256 can never overflow
  logic signed [ACC_W:0] q;                   // rounded value before the clamp
  logic signed [7:0]     zc;                  // clamped to -127 .. 127 (two's complement)
  logic        [7:0]     mag;                 // |zc|

  assign sum = $signed({acc[ACC_W-1], acc}) + $signed((ACC_W+1)'(1 << (SHIFT-1)));
  assign q   = sum >>> SHIFT;

  always_comb begin
    if      (q >  127) zc =  8'sd127;
    else if (q < -127) zc = -8'sd127;
    else               zc = q[7:0];
  end

  assign mag = zc[7] ? 8'(-zc) : 8'(zc);
  assign z   = {zc[7], mag[6:0]};

endmodule
