// afb.sv - Activation Function Block (spec section 5.2): requantize, register, sigmoid_core, register
// One block for the whole network, as in Medus. Two modes:
//   tanh_mode = 0 : y = S(sum)            0 .. 128     (gates f, i, o)
//   tanh_mode = 1 : y = 2*S(sum) - 128   -128 .. 128   (g and tanh(c))
// Latency 2 clocks. The register in the middle splits the longest path of the design (Fmax).
// tanh(v) = 2*sigmoid(2v) - 1: the caller doubles v by giving a shift that is one smaller.

module afb #(
  parameter int ACC_W = 25
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    in_valid,   // a sum arrives this cycle
  input  logic signed [ACC_W-1:0] in_data,
  input  logic        [3:0]       shift,      // requantize shift for this sum
  input  logic                    tanh_mode,
  output logic                    out_valid,  // high two cycles after in_valid
  output logic signed [8:0]       out_data    // signed Q1.7
);

  logic [7:0] z;                              // requantize output, sign-magnitude Q3.4
  logic [7:0] z_q;                            // the same, registered: sigmoid input
  logic       valid_q, tanh_q;                // in_valid and tanh_mode, one cycle later
  logic [7:0] y;                              // sigmoid output, 0 .. 128

  requantize #(.ACC_W(ACC_W)) u_rq (
    .acc   (in_data),
    .shift (shift),
    .z     (z)
  );

  sigmoid_core u_sig (
    .x (z_q),
    .y (y)
  );

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      z_q       <= '0;
      valid_q   <= 1'b0;
      tanh_q    <= 1'b0;
      out_valid <= 1'b0;
      out_data  <= '0;
    end
    else begin
      // clock 1: shift, round, clamp
      z_q       <= z;
      valid_q   <= in_valid;
      tanh_q    <= tanh_mode;
      // clock 2: sigmoid, and 2*y - 128 for tanh
      out_valid <= valid_q;
      out_data  <= tanh_q ? 9'({y, 1'b0} - 9'd128) : {1'b0, y};
    end
  end

endmodule
