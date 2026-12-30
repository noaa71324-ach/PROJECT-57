// cell_unit.sv - element-wise update of the LSTM state (spec section 5.4)
// One element per cycle, latency 2 clocks (products, then rounding and clamp):
//   op_h = 0 : c_new = clamp( ((f*c + 64) >>> 7) + ((i*gt + 2) >>> 2), +-32767 )     gt = g_j
//   op_h = 1 : h_new = (o*gt + 64) >>> 7                                             gt = tanh(c_new_j)
// The two operations never run in the same cycle, so i*g and o*tanh share one multiplier.
// Formats: f, i, o unsigned Q1.7 (0 .. 128); gt, h signed Q1.7 (-128 .. 128); c signed Q3.12.

module cell_unit (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               in_valid,
  input  logic               op_h,            // 0 = update c, 1 = compute h
  input  logic        [7:0]  f,
  input  logic        [7:0]  i,
  input  logic        [7:0]  o,
  input  logic signed [15:0] c,               // old cell state
  input  logic signed [8:0]  gt,              // g or tanh(c_new)
  output logic               c_valid,         // c_new is valid this cycle
  output logic signed [15:0] c_new,
  output logic               h_valid,         // h_new is valid this cycle
  output logic signed [8:0]  h_new
);

  // Clock 1: the products
  logic               v1, op1;
  logic signed [24:0] p_fc;                   // f*c : up to 128 * 32767
  logic signed [17:0] p_gt;                   // i*g or o*tanh : up to 128 * 128
  logic        [7:0]  gate;

  assign gate = op_h ? o : i;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v1 <= 1'b0; op1 <= 1'b0; p_fc <= '0; p_gt <= '0;
    end
    else begin
      v1   <= in_valid;
      op1  <= op_h;
      p_fc <= $signed({1'b0, f})    * c;
      p_gt <= $signed({1'b0, gate}) * gt;
    end
  end

  // Clock 2: round, add, clamp
  logic signed [24:0] r_fc;                   // (f*c + 64) >>> 7, Q3.12
  logic signed [17:0] r_ig;                   // (i*g + 2) >>> 2,  Q3.12
  logic signed [17:0] r_h;                    // (o*tanh + 64) >>> 7, Q1.7
  logic signed [25:0] sum;

  assign r_fc = (p_fc + 25'sd64) >>> 7;
  assign r_ig = (p_gt + 18'sd2)  >>> 2;
  assign r_h  = (p_gt + 18'sd64) >>> 7;
  assign sum  = 26'(r_fc) + 26'(r_ig);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      c_valid <= 1'b0; h_valid <= 1'b0; c_new <= '0; h_new <= '0;
    end
    else begin
      c_valid <= v1 && !op1;
      h_valid <= v1 &&  op1;
      if      (sum >  32767) c_new <=  16'sd32767;
      else if (sum < -32767) c_new <= -16'sd32767;
      else                   c_new <= sum[15:0];
      h_new <= r_h[8:0];
    end
  end

endmodule
