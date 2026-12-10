// afb.sv - Activation Function Block (spec section 6.4): requantize + sigmoid_core + one register
// One block for the whole network, as in Medus. It takes the sums that leave the SR chain
// (one per cycle) and gives the hidden activations y = sigmoid(z), one cycle later.
// The output layer is RAW: its logits do not pass through the AFB (they go straight to argmax).

module afb #(
  parameter int ACC_W = 25,
  parameter int SHIFT = 9
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    in_valid,   // a sum arrives this cycle
  input  logic signed [ACC_W-1:0] in_data,    // the sum (accumulator value)
  output logic                    out_valid,  // high one cycle after in_valid
  output logic [7:0]              out_data    // activation, unsigned Q1.7 (0 .. 128)
);

  logic [7:0] z;                              // sigmoid input, sign-magnitude Q3.4
  logic [7:0] y;                              // sigmoid output, Q1.7

  requantize #(.ACC_W(ACC_W), .SHIFT(SHIFT)) u_rq (
    .acc (in_data),
    .z   (z)
  );

  sigmoid_core u_sig (
    .x (z),
    .y (y)
  );

  // Output register: latency T_AFB = 1 cycle
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      out_valid <= 1'b0;
      out_data  <= '0;
    end
    else begin
      out_valid <= in_valid;
      out_data  <= y;
    end
  end

endmodule
