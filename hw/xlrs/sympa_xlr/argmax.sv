// argmax.sv - index of the largest logit (spec section 6.5)
// Takes the N_OUT logits of the output layer one per accepted cycle (gaps allowed),
// in order 0, 1, ..., N_OUT-1, and keeps the index of the largest so far.
// It replaces the best only on a strictly greater value, so on a tie the lowest index wins.
// One cycle after the last logit, out_valid is high for one cycle and out_idx holds the answer
// (held until the next answer). Then it is ready for the next set of N_OUT logits.

module argmax #(
  parameter int ACC_W = 25,                   // logit width
  parameter int N_OUT = 10                    // logits per inference
)(
  input  logic                    clk,
  input  logic                    rst_n,
  input  logic                    in_valid,   // a logit arrives this cycle
  input  logic signed [ACC_W-1:0] in_data,    // the logit
  output logic                    out_valid,  // one-cycle pulse: out_idx is the new answer
  output logic [7:0]              out_idx     // index of the largest logit
);

  localparam int CW = (N_OUT > 1) ? $clog2(N_OUT) : 1;

  logic [CW-1:0]           cnt;               // index of the logit that arrives now
  logic signed [ACC_W-1:0] best_val;          // largest logit so far
  logic [7:0]              best_idx;          // its index
  logic                    take;              // this logit becomes the new best
  logic [7:0]              new_idx;           // best index including this logit

  // The first logit of a set is always taken; later ones only if strictly greater
  assign take    = (cnt == '0) || (in_data > best_val);
  assign new_idx = take ? 8'(cnt) : best_idx;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cnt       <= '0;
      best_val  <= '0;
      best_idx  <= '0;
      out_valid <= 1'b0;
      out_idx   <= '0;
    end
    else begin
      out_valid <= 1'b0;
      if (in_valid) begin
        if (take) begin
          best_val <= in_data;
          best_idx <= 8'(cnt);
        end
        if (cnt == CW'(N_OUT-1)) begin        // last logit of the set: give the answer
          cnt       <= '0;
          out_valid <= 1'b1;
          out_idx   <= new_idx;
        end
        else cnt <= cnt + 1'b1;
      end
    end
  end

endmodule
