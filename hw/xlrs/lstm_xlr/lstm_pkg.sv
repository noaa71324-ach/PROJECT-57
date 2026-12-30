// lstm_pkg.sv - definitions shared by all SYMPA-LSTM modules (spec section 5)
// Compile this file first.

package lstm_pkg;

  // npe accumulator operations
  localparam logic [1:0] ACC_NOP     = 2'd0;  // hold
  localparam logic [1:0] ACC_BIAS_HI = 2'd1;  // remember the bias high byte (from w)
  localparam logic [1:0] ACC_BIAS_LO = 2'd2;  // acc <= sign-extend({high byte, w})
  localparam logic [1:0] ACC_MAC     = 2'd3;  // acc <= acc + x*w

  // npe shift-register operations, independent of the accumulator operation:
  // the chain can shift the sums of one gate out while the NPEs compute the next gate
  localparam logic [1:0] SR_HOLD  = 2'd0;     // hold
  localparam logic [1:0] SR_LOAD  = 2'd1;     // sr <= acc
  localparam logic [1:0] SR_SHIFT = 2'd2;     // sr <= sr_in

endpackage
