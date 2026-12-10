// sigmoid_core.sv - the combinational datapath of sigmoid_57, unchanged (spec section 6.4)
// Copied from $MY_K5_XLRS/sigmoid_57/sigmoid_57.sv: the same signals and the same equations.
// Only the registers and the host-register interface are left out:
// x_reg became the input x, sigma_x became the output y.
//
// x: 8-bit sign-magnitude Q3.4 (bit 7 = sign, bits 6:0 = |x| * 16), -7.9375 .. 7.9375
// y: unsigned Q1.7 (y * 128), 0 .. 128

module sigmoid_core (
  input  logic [7:0] x,
  output logic [7:0] y
);

  // Combinational datapath, same names as software_sigmoid_model() in the C code
  logic        sign;
  logic [6:0]  abs_x;
  logic [6:1]  s;
  logic [2:0]  interval_idx;
  logic [12:0] abs_x_q1_10;
  logic [12:0] shift_add_result;
  logic [12:0] intercept_q1_10;
  logic [12:0] mx_plus_c_q1_10;
  logic [7:0]  sigma_abs_x;
  logic [7:0]  sigma_x;

  // Extract sign (MSB) and absolute value
  assign sign  = x[7];
  assign abs_x = x[6:0];

  // Domain interval decoder, comparator free (based on Eq. 23 of the paper).
  // Matching the intervals of Table II and the C model.
  assign s[1] = abs_x[4] | (abs_x[3] & (abs_x[2] | (abs_x[1] & abs_x[0]))); // 0.6875 <= |x|
  assign s[2] = abs_x[5] | (abs_x[3] & abs_x[4]);                           // 1.5    <= |x|
  assign s[3] = (abs_x[2] | abs_x[3]) & ~abs_x[4] & abs_x[5];               // 2.25   <= |x|
  assign s[4] = abs_x[4] & abs_x[5] & ~abs_x[6];                            // 3      <= |x|
  assign s[5] = ~abs_x[4] & ~abs_x[5] & abs_x[6];                           // 4      <= |x|
  assign s[6] = (abs_x[4] | abs_x[5]) & abs_x[6];                           // 5      <= |x|

  // Priority encoder, s[6] has the highest priority
  assign interval_idx[2] = s[6] | s[5] | s[4];
  assign interval_idx[1] = s[6] | (~(s[4] | s[5]) & (s[2] | s[3]));
  assign interval_idx[0] = ~s[6] & (s[5] | (~s[4] & (s[3] | (~s[2] & s[1]))));

  assign abs_x_q1_10 = {abs_x, 6'b0}; // abs_x << 6

  // Shift add network (y = mx + c) calculated in Q1.10 for precision
  always_comb begin
    case (interval_idx)
      3'd0: begin
        intercept_q1_10  = 13'd64 << 3;
        shift_add_result = abs_x_q1_10 >> 2;
      end
      3'd1: begin
        intercept_q1_10  = 13'd69 << 3;
        shift_add_result = (abs_x_q1_10 >> 3) + (abs_x_q1_10 >> 4);
      end
      3'd2: begin
        intercept_q1_10  = 13'd80 << 3;
        shift_add_result = abs_x_q1_10 >> 3;
      end
      3'd3: begin
        intercept_q1_10  = 13'd98 << 3;
        shift_add_result = abs_x_q1_10 >> 4;
      end
      3'd4: begin
        intercept_q1_10  = 13'd110 << 3;
        shift_add_result = abs_x_q1_10 >> 5;
      end
      3'd5: begin
        intercept_q1_10  = 13'd118 << 3;
        shift_add_result = abs_x_q1_10 >> 6;
      end
      default: begin // interval 6, saturation
        intercept_q1_10  = 13'd128 << 3;
        shift_add_result = '0;
      end
    endcase
  end

  assign mx_plus_c_q1_10 = shift_add_result + intercept_q1_10;

  // Return to Q1.7
  assign sigma_abs_x = mx_plus_c_q1_10[10:3];

  // Conditional 2's complement for symmetry
  assign sigma_x = sign ? (8'd128 - sigma_abs_x) : sigma_abs_x;

  assign y = sigma_x;

endmodule
