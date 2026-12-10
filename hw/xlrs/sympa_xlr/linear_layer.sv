// linear_layer.sv - first linear layer: weight_mem + N_NPE x npe + SR chain + a small controller
// After start: loads the bias (2 rows), then takes N_IN inputs one per cycle (gaps allowed)
// and broadcasts each input to all NPEs with its weight row. Then every NPE copies its sum
// into its shift register (SR), and the SR chain shifts the sums out through NPE 0,
// one per cycle, neuron 0 first: out_valid is high for N_NPE cycles, out_data = sum of
// neuron 0, 1, 2, ... When done is high, all sums have been sent out and
// acc[j] still holds  bias_j + sum_k x_k * w_jk  for every neuron j.
//
// Weight memory layout (spec section 6.1): row 0 = bias high bytes, row 1 = bias low bytes,
// row 2+k = weights of input k. Lane j of every row belongs to NPE j.
// SR chain (spec section 6.3): NPE j takes the SR of NPE j+1; the last NPE takes 0.
// The operation codes (OP_*) come from sympa_pkg.sv.

import sympa_pkg::*;

module linear_layer #(
  parameter int N_IN  = 784,                  // inputs per inference
  parameter int N_NPE = 64,                   // neurons (one NPE each)
  parameter int DEPTH = 1024,                 // weight memory rows
  parameter int ACC_W = 25,                   // accumulator width
  parameter int AW    = $clog2(DEPTH)
)(
  input  logic                         clk,
  input  logic                         rst_n,
  // weight memory write port (used to load the weights before start)
  input  logic                         wr_en,
  input  logic [AW-1:0]                wr_addr,
  input  logic [N_NPE*8-1:0]           wr_data,
  // control
  input  logic                         start,     // one-cycle pulse: begin a new inference
  output logic                         done,      // high when all sums were sent out
  // input stream: x_0 .. x_(N_IN-1), one byte per accepted cycle
  input  logic                         in_valid,
  output logic                         in_ready,
  input  logic [7:0]                   in_data,
  // output stream from the SR chain: sum of neuron 0, 1, ..., N_NPE-1, one per cycle
  output logic                         out_valid,
  output logic signed [ACC_W-1:0]      out_data,
  // results: acc[j] = neuron j (kept for the testbenches)
  output logic [N_NPE-1:0][ACC_W-1:0]  acc
);

  typedef enum logic [2:0] {IDLE, BIAS_HI, BIAS_LO, RUN, DRAIN, LOAD, SHIFT, DONE} state_t;

  localparam int SW = (N_NPE > 1) ? $clog2(N_NPE) : 1;

  state_t                  state;
  logic [$clog2(N_IN)-1:0] k;                 // index of the next input
  logic                    drain_cnt;         // counts the 2 drain cycles
  logic [SW-1:0]           sh_cnt;            // counts the N_NPE shift cycles

  // ---------------------------------------------------------------------------
  // Stage 0 (this cycle): choose the weight row, the operation and the input
  // ---------------------------------------------------------------------------
  logic [AW-1:0] rd_addr;
  logic [2:0]    op_now;
  logic [7:0]    x_now;
  logic          accept;

  assign in_ready  = (state == RUN);
  assign accept    = in_valid && in_ready;
  assign done      = (state == DONE);
  assign out_valid = (state == SHIFT);

  always_comb begin
    rd_addr = '0;
    op_now  = OP_NOP;
    x_now   = '0;
    case (state)
      BIAS_HI: begin rd_addr = AW'(0); op_now = OP_BIAS_HI; end
      BIAS_LO: begin rd_addr = AW'(1); op_now = OP_BIAS_LO; end
      RUN:     if (accept) begin
                 rd_addr = AW'(2 + k);
                 op_now  = OP_MAC;
                 x_now   = in_data;
               end
      default: ;                              // IDLE, DRAIN, LOAD, SHIFT, DONE: NOP
    endcase
  end

  // ---------------------------------------------------------------------------
  // Controller
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state     <= IDLE;
      k         <= '0;
      drain_cnt <= 1'b0;
      sh_cnt    <= '0;
    end
    else begin
      case (state)
        IDLE, DONE: if (start) begin state <= BIAS_HI; k <= '0; end
        BIAS_HI:    state <= BIAS_LO;
        BIAS_LO:    state <= RUN;
        RUN:        if (accept) begin
                      if (k == N_IN-1) begin state <= DRAIN; drain_cnt <= 1'b0; end
                      else k <= k + 1'b1;
                    end
        DRAIN:      if (drain_cnt) state <= LOAD;  // 2 cycles: the last MAC reaches the NPEs
                    else drain_cnt <= 1'b1;
        LOAD:       begin state <= SHIFT; sh_cnt <= '0; end   // every NPE: sr <= acc
        SHIFT:      if (sh_cnt == SW'(N_NPE-1)) state <= DONE; // N_NPE cycles, one sum each
                    else sh_cnt <= sh_cnt + 1'b1;
        default:    state <= IDLE;
      endcase
    end
  end

  // ---------------------------------------------------------------------------
  // Delay op and x by 2 cycles, to meet the weight row (weight_mem latency = 2)
  // ---------------------------------------------------------------------------
  logic [2:0] op_p1, op_p2;
  logic [7:0] x_p1,  x_p2;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      op_p1 <= OP_NOP; op_p2 <= OP_NOP;
      x_p1  <= '0;     x_p2  <= '0;
    end
    else begin
      op_p1 <= op_now; x_p1 <= x_now;
      op_p2 <= op_p1;  x_p2 <= x_p1;
    end
  end

  // LOAD_SR and SHIFT need no weight row, so they go to the NPEs at once (no 2-cycle delay).
  // The delay line holds only NOPs then, because DRAIN has emptied it.
  logic [2:0] npe_op;

  always_comb begin
    case (state)
      LOAD:    npe_op = OP_LOAD_SR;
      SHIFT:   npe_op = OP_SHIFT;
      default: npe_op = op_p2;
    endcase
  end

  // ---------------------------------------------------------------------------
  // Weight memory, the NPEs and the SR chain
  // ---------------------------------------------------------------------------
  logic [N_NPE*8-1:0]          w_row;         // one row: one weight byte per NPE
  logic [N_NPE-1:0][ACC_W-1:0] sr_all;        // SR of every NPE (same style as acc)

  weight_mem #(.N_NPE(N_NPE), .DEPTH(DEPTH)) u_wmem (
    .clk     (clk),
    .wr_en   (wr_en),
    .wr_addr (wr_addr),
    .wr_data (wr_data),
    .rd_addr (rd_addr),
    .rd_data (w_row)
  );

  genvar j;
  generate
    for (j = 0; j < N_NPE; j++) begin : g_npe
      logic signed [ACC_W-1:0] acc_j;
      logic signed [ACC_W-1:0] sr_j;
      logic signed [ACC_W-1:0] sr_in_j;

      // SR chain: take the SR of the next NPE; the last NPE takes 0
      if (j == N_NPE-1) begin : g_last
        assign sr_in_j = '0;
      end
      else begin : g_mid
        assign sr_in_j = sr_all[j+1];
      end

      npe #(.ACC_W(ACC_W)) u_npe (
        .clk   (clk),
        .rst_n (rst_n),
        .op    (npe_op),
        .x     (x_p2),
        .w     (w_row[8*j +: 8]),             // lane j
        .sr_in (sr_in_j),
        .acc   (acc_j),
        .sr    (sr_j)
      );

      assign acc[j]    = acc_j;
      assign sr_all[j] = sr_j;
    end
  endgenerate

  assign out_data = sr_all[0];                // NPE 0 is the end of the chain

endmodule
