// sympa_core.sv - the whole MLP N_IN - N_HID - N_OUT on one array of NPEs (spec sections 5 to 7)
//
// After start, one inference runs on its own:
//   layer 1 : load bias 1, then N_IN inputs x_k from in_data (one per accepted cycle, gaps allowed),
//             each broadcast to all NPEs with its weight row; then LOAD_SR.
//   layer 2 : the SR chain shifts the N_HID sums out through NPE 0, one per cycle; each passes the
//             AFB (requantize + sigmoid) and comes back as the input x of layer 2, on the SAME NPEs.
//             The chain shifts while the NPEs compute (OP_MAC_SHIFT); then LOAD_SR again.
//   output  : the chain shifts the N_OUT logits out (RAW, no AFB) to out_data and to argmax.
// done is high when argmax_idx holds the class; cycles = clock edges from start to done.
//
// Weight memory (spec section 6.1), B2 = N_IN + 2:
//   rows 0, 1           : layer-1 bias, high byte then low byte
//   rows 2 .. N_IN+1    : layer-1 weights, row 2+k = input k
//   rows B2, B2+1       : layer-2 bias (lanes 0 .. N_OUT-1)
//   rows B2+2 .. B2+1+N_HID : layer-2 weights, row B2+2+k = hidden unit k
// One NPE per hidden unit: N_NPE = N_HID. Lanes N_OUT .. N_NPE-1 of the layer-2 rows hold 0.

import sympa_pkg::*;

module sympa_core #(
  parameter int N_IN  = 784,                  // inputs
  parameter int N_HID = 64,                   // hidden units = NPEs
  parameter int N_OUT = 10,                   // outputs (classes)
  parameter int DEPTH = 1024,                 // weight memory rows (at least 2*2 + N_IN + N_HID)
  parameter int ACC_W = 25,                   // accumulator width
  parameter int SHIFT = 9,                    // requantize shift of the hidden layer
  parameter int AW    = $clog2(DEPTH)
)(
  input  logic                         clk,
  input  logic                         rst_n,
  // weight memory write port (load the weights before start)
  input  logic                         wr_en,
  input  logic [AW-1:0]                wr_addr,
  input  logic [N_HID*8-1:0]           wr_data,
  // control
  input  logic                         start,       // one-cycle pulse: begin an inference
  output logic                         busy,        // high from start until done
  output logic                         done,        // high when argmax_idx holds the class
  output logic [31:0]                  cycles,      // clock edges from start to done
  // input stream: x_0 .. x_(N_IN-1), unsigned Q1.7
  input  logic                         in_valid,
  output logic                         in_ready,
  input  logic [7:0]                   in_data,
  // output stream: logit 0 .. N_OUT-1, one per cycle
  output logic                         out_valid,
  output logic signed [ACC_W-1:0]      out_data,
  // the class
  output logic                         argmax_valid, // one-cycle pulse, same cycle done rises
  output logic [7:0]                   argmax_idx
);

  localparam int N_NPE = N_HID;
  localparam int B2    = N_IN + 2;            // first row of layer 2

  // Parameter checks, simulation only
  // synthesis translate_off
  initial begin
    if (DEPTH < B2 + 2 + N_HID) $error("sympa_core: DEPTH %0d is too small, need %0d rows", DEPTH, B2 + 2 + N_HID);
    if (N_OUT > N_HID)          $error("sympa_core: N_OUT must not be larger than N_HID");
  end
  // synthesis translate_on

  typedef enum logic [3:0] {
    IDLE,
    L1_BHI, L1_BLO,       // read layer-1 bias rows
    L1_RUN,               // N_IN inputs
    L1_D1,                // the last layer-1 MAC is on its way to the NPEs
    L1_D2,                // ... and reaches them; read layer-2 bias high row
    L1_LOAD,              // LOAD_SR (layer-1 sums -> SR); read layer-2 bias low row
    L2_WAIT,              // 2 cycles: layer-2 bias reaches the NPEs
    L2_RUN,               // N_HID cycles: shift one hidden sum into the AFB per cycle
    L2_DRAIN,             // 3 cycles: last AFB output, its MAC reaches the NPEs
    L2_LOAD,              // LOAD_SR (logits -> SR)
    OUT,                  // N_OUT cycles: shift the logits out to out_data and argmax
    DONE
  } state_t;

  state_t                    state;
  logic [$clog2(N_IN)-1:0]   k;               // layer-1 input index
  logic [$clog2(N_HID+1)-1:0] h;              // counts the L2_RUN cycles
  logic [$clog2(N_HID+1)-1:0] j;              // layer-2 input index (AFB outputs)
  logic [$clog2(N_OUT+1)-1:0] o;              // counts the OUT cycles
  logic [1:0]                wcnt;            // counts the wait / drain cycles

  // AFB
  logic                      afb_valid;
  logic [7:0]                afb_y;

  // ---------------------------------------------------------------------------
  // Stage 0: choose the weight row, the operation and the input for the NPEs
  // (the operation and x are delayed 2 cycles to meet the weight row)
  // ---------------------------------------------------------------------------
  logic [AW-1:0] rd_addr;
  logic [2:0]    op_now;
  logic [7:0]    x_now;
  logic          accept;

  assign in_ready = (state == L1_RUN);
  assign accept   = in_valid && in_ready;

  always_comb begin
    rd_addr = '0;
    op_now  = OP_NOP;
    x_now   = '0;
    if (afb_valid) begin                      // layer 2: an activation comes out of the AFB
      rd_addr = AW'(B2 + 2 + j);
      op_now  = OP_MAC;
      x_now   = afb_y;
    end
    else begin
      case (state)
        L1_BHI:  begin rd_addr = AW'(0);      op_now = OP_BIAS_HI; end
        L1_BLO:  begin rd_addr = AW'(1);      op_now = OP_BIAS_LO; end
        L1_RUN:  if (accept) begin
                   rd_addr = AW'(2 + k);
                   op_now  = OP_MAC;
                   x_now   = in_data;
                 end
        L1_D2:   begin rd_addr = AW'(B2);     op_now = OP_BIAS_HI; end
        L1_LOAD: begin rd_addr = AW'(B2 + 1); op_now = OP_BIAS_LO; end
        default: ;
      endcase
    end
  end

  // ---------------------------------------------------------------------------
  // Controller
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state  <= IDLE;
      k      <= '0;
      h      <= '0;
      j      <= '0;
      o      <= '0;
      wcnt   <= '0;
      cycles <= '0;
    end
    else begin
      if (state != IDLE && state != DONE) cycles <= cycles + 1;
      if (afb_valid) j <= j + 1'b1;           // next layer-2 weight row

      case (state)
        IDLE, DONE: if (start) begin state <= L1_BHI; k <= '0; cycles <= 32'd1; end
        L1_BHI:     state <= L1_BLO;
        L1_BLO:     state <= L1_RUN;
        L1_RUN:     if (accept) begin
                      if (k == N_IN-1) state <= L1_D1;
                      else k <= k + 1'b1;
                    end
        L1_D1:      state <= L1_D2;
        L1_D2:      state <= L1_LOAD;
        L1_LOAD:    begin state <= L2_WAIT; wcnt <= '0; j <= '0; end
        L2_WAIT:    if (wcnt == 2'd1) begin state <= L2_RUN; h <= '0; end
                    else wcnt <= wcnt + 1'b1;
        L2_RUN:     if (h == N_HID-1) begin state <= L2_DRAIN; wcnt <= '0; end
                    else h <= h + 1'b1;
        L2_DRAIN:   if (wcnt == 2'd2) state <= L2_LOAD;
                    else wcnt <= wcnt + 1'b1;
        L2_LOAD:    begin state <= OUT; o <= '0; end
        OUT:        if (o == N_OUT-1) state <= DONE;
                    else o <= o + 1'b1;
        default:    state <= IDLE;
      endcase
    end
  end

  assign busy      = (state != IDLE) && (state != DONE);
  assign done      = (state == DONE);
  assign out_valid = (state == OUT);

  // ---------------------------------------------------------------------------
  // Delay op and x by 2 cycles (weight_mem latency = 2)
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

  // LOAD_SR and SHIFT need no weight row, so they go to the NPEs at once.
  // The schedule makes sure the delayed op is NOP during LOAD_SR, and NOP or MAC during a shift.
  logic       shift_now;
  logic [2:0] npe_op;

  assign shift_now = (state == L2_RUN) || (state == OUT);

  always_comb begin
    if (state == L1_LOAD || state == L2_LOAD) npe_op = OP_LOAD_SR;
    else if (shift_now)                       npe_op = (op_p2 == OP_MAC) ? OP_MAC_SHIFT : OP_SHIFT;
    else                                      npe_op = op_p2;
  end

  // ---------------------------------------------------------------------------
  // Weight memory, NPEs and SR chain (as in linear_layer)
  // ---------------------------------------------------------------------------
  logic [N_NPE*8-1:0]          w_row;
  logic [N_NPE-1:0][ACC_W-1:0] sr_all;        // SR of every NPE
  logic signed [ACC_W-1:0]     sr0;           // end of the chain

  weight_mem #(.N_NPE(N_NPE), .DEPTH(DEPTH)) u_wmem (
    .clk     (clk),
    .wr_en   (wr_en),
    .wr_addr (wr_addr),
    .wr_data (wr_data),
    .rd_addr (rd_addr),
    .rd_data (w_row)
  );

  genvar g;
  generate
    for (g = 0; g < N_NPE; g++) begin : g_npe
      logic signed [ACC_W-1:0] acc_g;
      logic signed [ACC_W-1:0] sr_g;
      logic signed [ACC_W-1:0] sr_in_g;

      if (g == N_NPE-1) begin : g_last
        assign sr_in_g = '0;
      end
      else begin : g_mid
        assign sr_in_g = sr_all[g+1];
      end

      npe #(.ACC_W(ACC_W)) u_npe (
        .clk   (clk),
        .rst_n (rst_n),
        .op    (npe_op),
        .x     (x_p2),
        .w     (w_row[8*g +: 8]),
        .sr_in (sr_in_g),
        .acc   (acc_g),
        .sr    (sr_g)
      );

      assign sr_all[g] = sr_g;
    end
  endgenerate

  assign sr0      = sr_all[0];
  assign out_data = sr0;

  // ---------------------------------------------------------------------------
  // AFB: hidden sums -> activations (layer 2 input), one cycle later
  // ---------------------------------------------------------------------------
  afb #(.ACC_W(ACC_W), .SHIFT(SHIFT)) u_afb (
    .clk       (clk),
    .rst_n     (rst_n),
    .in_valid  (state == L2_RUN),
    .in_data   (sr0),
    .out_valid (afb_valid),
    .out_data  (afb_y)
  );

  // ---------------------------------------------------------------------------
  // argmax over the logits (RAW, no AFB)
  // ---------------------------------------------------------------------------
  argmax #(.ACC_W(ACC_W), .N_OUT(N_OUT)) u_argmax (
    .clk       (clk),
    .rst_n     (rst_n),
    .in_valid  (out_valid),
    .in_data   (sr0),
    .out_valid (argmax_valid),
    .out_idx   (argmax_idx)
  );

endmodule
