// npe.sv - one Neural Processing Element (spec section 5.1)
// Loads a 16-bit bias, then adds x*w once per cycle. Its shift register (SR) works at the same time.
// Changes from the MLP design: x is signed (h can be negative), and acc and sr have separate operations.

import lstm_pkg::*;

module npe #(
  parameter int ACC_W = 25                    // accumulator width
)(
  input  logic                    clk,
  input  logic                    rst_n,      // active-low reset
  input  logic [1:0]              acc_op,     // ACC_* : what the accumulator does this cycle
  input  logic [1:0]              sr_op,      // SR_*  : what the shift register does this cycle
  input  logic signed [8:0]       x,          // broadcast input, signed Q1.7, -128 .. 128
  input  logic [7:0]              w,          // weight (signed) or a bias byte
  input  logic signed [ACC_W-1:0] sr_in,      // SR value of the next NPE (used by SR_SHIFT)
  output logic signed [ACC_W-1:0] acc,        // running sum
  output logic signed [ACC_W-1:0] sr          // shift register
);

  logic [7:0]         bias_hi;                // bias high byte, held between BIAS_HI and BIAS_LO
  logic signed [16:0] prod;                   // x*w for |x| <= 128: -16,384 .. 16,384

  assign prod = 17'(x * $signed(w));          // one 9x9 embedded multiplier

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc     <= '0;
      bias_hi <= '0;
    end
    else begin
      case (acc_op)
        ACC_BIAS_HI: bias_hi <= w;
        ACC_BIAS_LO: acc     <= ACC_W'($signed({bias_hi, w}));  // 16-bit bias, sign-extended
        ACC_MAC:     acc     <= acc + ACC_W'(prod);             // sign-extended product
        default:     ;                                          // ACC_NOP: hold
      endcase
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) sr <= '0;
    else begin
      case (sr_op)
        SR_LOAD:  sr <= acc;                  // the value acc has before this clock edge
        SR_SHIFT: sr <= sr_in;
        default:  ;                           // SR_HOLD
      endcase
    end
  end

endmodule
