// lstm_core.sv - the whole LSTM network on one array of NPEs (spec sections 5 to 7)
//
// Load the weights and one recording (N_STEPS x N_IN values) first, then pulse start.
// Every time step runs in three parts:
//   GATES : the NPEs compute the sums of gates f, i, o, g one after the other (bias + N_IN + N_HID
//           rows each). When a gate is finished its sums are copied to the SR chain, and the chain
//           shifts them out through the AFB while the NPEs already compute the next gate.
//           f, i and o are stored; every g_j goes to cell_unit, which writes the new c_j.
//   TANH  : every new c_j goes through the AFB (tanh) to cell_unit, which writes the new h_j.
//           h changes only here, after all four gates have used the old h, so one h memory is enough.
// After the last step:
//   OUTL  : output layer, N_OUT sums of the last h, shifted RAW (no AFB) to out_data and argmax.
// done is high when argmax_idx holds the class; cycles = clock edges from start to done.
//
// Weight memory (spec section 6.1), G = 2 + N_IN + N_HID rows per gate, gate order f, i, o, g:
//   row k*G, k*G+1 : bias of gate k, high byte then low byte
//   then N_IN rows : weights of x_0 .. ,  then N_HID rows : weights of h_0 ..
//   row 4*G ..     : output layer: bias high, bias low, N_HID rows (lanes 0 .. N_OUT-1)
// The schedule reads these rows strictly in order, so the row address is just a counter.

import lstm_pkg::*;

module lstm_core #(
  parameter int N_IN    = 10,                 // inputs per step (MFCC values)
  parameter int N_HID   = 64,                 // LSTM units = NPEs
  parameter int N_OUT   = 12,                 // classes
  parameter int N_STEPS = 49,                 // time steps per recording
  parameter int DEPTH   = 512,                // weight memory rows (at least 370)
  parameter int ACC_W   = 25,                 // accumulator width
  parameter int AW      = $clog2(DEPTH),
  parameter int XW      = $clog2(N_STEPS*N_IN)
)(
  input  logic                    clk,
  input  logic                    rst_n,
  // weight memory write port
  input  logic                    w_wr_en,
  input  logic [AW-1:0]           w_wr_addr,
  input  logic [N_HID*8-1:0]      w_wr_data,
  // input memory write port: address = step*N_IN + index, signed Q1.7
  input  logic                    x_wr_en,
  input  logic [XW-1:0]           x_wr_addr,
  input  logic signed [8:0]       x_wr_data,
  // control
  input  logic [15:0]             shift_cfg,  // requantize shifts {g, o, i, f}, 4 bits each
  input  logic                    start,      // one-cycle pulse, ignored while busy
  output logic                    busy,
  output logic                    done,       // high when argmax_idx holds the class
  output logic [31:0]             cycles,     // clock edges from start to done
  // output stream: logit 0 .. N_OUT-1, one per cycle
  output logic                    out_valid,
  output logic signed [ACC_W-1:0] out_data,
  // the class
  output logic                    argmax_valid, // one-cycle pulse, same cycle done rises
  output logic [7:0]              argmax_idx
);

  localparam int HW     = $clog2(N_HID);
  localparam int G_ROWS = 2 + N_IN + N_HID;   // rows of one gate
  localparam int O_ROWS = 2 + N_HID;          // rows of the output layer
  localparam int RW     = $clog2(G_ROWS);
  localparam int SW     = $clog2(N_STEPS+1);

  // What the sums in the SR chain are
  localparam logic [2:0] SUM_F = 3'd0, SUM_I = 3'd1, SUM_O = 3'd2, SUM_G = 3'd3, SUM_OUT = 3'd4;

  localparam logic [3:0] SHIFT_TANH_C = 4'd7; // c is Q3.12 -> Q3.4, minus 1 for the 2 in tanh

  // Parameter checks, simulation only
  // synthesis translate_off
  initial begin
    if (DEPTH < 4*G_ROWS + O_ROWS) $error("lstm_core: DEPTH %0d is too small, need %0d rows", DEPTH, 4*G_ROWS + O_ROWS);
    if (N_OUT > N_HID)             $error("lstm_core: N_OUT must not be larger than N_HID");
  end
  // synthesis translate_on

  typedef enum logic [2:0] {
    IDLE,
    GATES,                // issue the rows of f, i, o, g
    WAIT_C,               // the g sums shift out and c is updated
    TANH,                 // read c_0 .. c_(N_HID-1), one per cycle
    WAIT_H,               // the last h values are written
    OUTL,                 // issue the rows of the output layer
    WAIT_OUT,             // the logits shift out
    DONE
  } state_t;

  state_t          state;
  logic [SW-1:0]   step;                      // time step, 0 .. N_STEPS-1
  logic [2:0]      gate;                      // SUM_* that the NPEs compute now
  logic [RW-1:0]   r;                         // row inside this gate
  logic [AW-1:0]   w_addr;                    // weight row
  logic [XW-1:0]   x_base;                    // step * N_IN
  logic [HW-1:0]   tj;                        // element index of the TANH pass
  logic            first_step;                // h and c count as 0

  assign first_step = (step == '0);

  // ---------------------------------------------------------------------------
  // Stage 0: issue one weight row per cycle, with its operation and input address
  // ---------------------------------------------------------------------------
  logic          issue;                       // a row is issued this cycle
  logic          last_row;                    // ... and it is the last one of this gate
  logic [1:0]    op_now;
  logic          sel_h;                       // this row belongs to an h value (else to an x value)
  logic [XW-1:0] x_addr;
  logic [HW-1:0] h_addr;

  assign issue    = (state == GATES) || (state == OUTL);
  assign last_row = (state == GATES && r == RW'(G_ROWS-1)) || (state == OUTL && r == RW'(O_ROWS-1));
  assign sel_h    = (state == OUTL) || (r >= RW'(2 + N_IN));
  assign x_addr   = x_base + XW'(r) - XW'(2);
  assign h_addr   = (state == OUTL) ? HW'(r - RW'(2)) : HW'(r - RW'(2 + N_IN));

  always_comb begin
    if      (!issue)       op_now = ACC_NOP;
    else if (r == RW'(0))  op_now = ACC_BIAS_HI;
    else if (r == RW'(1))  op_now = ACC_BIAS_LO;
    else                   op_now = ACC_MAC;
  end

  // ---------------------------------------------------------------------------
  // Controller
  // ---------------------------------------------------------------------------
  logic            chain_on;                  // the SR chain shifts one sum out this cycle
  logic            chain_last;                // ... and it is the last one
  logic [2:0]      chain_sum;                 // SUM_* in the chain
  logic            h_done;                    // the last h value is written this cycle

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state  <= IDLE;
      step   <= '0;
      gate   <= SUM_F;
      r      <= '0;
      w_addr <= '0;
      x_base <= '0;
      tj     <= '0;
      cycles <= '0;
    end
    else begin
      if (busy) cycles <= cycles + 1;
      if (issue) begin
        w_addr <= w_addr + 1'b1;
        r      <= last_row ? '0 : r + 1'b1;
        if (last_row) gate <= gate + 1'b1;
      end

      case (state)
        IDLE, DONE: if (start) begin
                      state  <= GATES;
                      step   <= '0;
                      gate   <= SUM_F;
                      r      <= '0;
                      w_addr <= '0;
                      x_base <= '0;
                      cycles <= 32'd1;
                    end
        GATES:      if (last_row && gate == SUM_G) state <= WAIT_C;
        WAIT_C:     if (chain_last && chain_sum == SUM_G) begin state <= TANH; tj <= '0; end
        TANH:       if (tj == HW'(N_HID-1)) state <= WAIT_H;
                    else tj <= tj + 1'b1;
        WAIT_H:     if (h_done) begin
                      if (step == SW'(N_STEPS-1)) state <= OUTL;   // gate is already SUM_OUT
                      else begin
                        state  <= GATES;
                        step   <= step + 1'b1;
                        gate   <= SUM_F;
                        w_addr <= '0;
                        x_base <= x_base + XW'(N_IN);
                      end
                    end
        OUTL:       if (last_row) state <= WAIT_OUT;
        WAIT_OUT:   if (chain_last && chain_sum == SUM_OUT) state <= DONE;
        default:    state <= IDLE;
      endcase
    end
  end

  assign busy = (state != IDLE) && (state != DONE);
  assign done = (state == DONE);

  // ---------------------------------------------------------------------------
  // Memories for x and h, and a 2-cycle delay of the operation to meet them
  // (weight_mem and vec_mem both have a read latency of 2)
  // ---------------------------------------------------------------------------
  logic [1:0]        op_p1, op_p2;
  logic              selh_p1, selh_p2;
  logic              zeroh_p1, zeroh_p2;
  logic              last_p1, last_p2, last_p3;
  logic [2:0]        sum_p1, sum_p2, sum_p3;
  logic signed [8:0] x_rd, h_rd, x_npe;
  logic              h_wr_en;
  logic [HW-1:0]     h_wr_addr;
  logic signed [8:0] h_new;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      op_p1    <= ACC_NOP; op_p2    <= ACC_NOP;
      selh_p1  <= 1'b0;    selh_p2  <= 1'b0;
      zeroh_p1 <= 1'b0;    zeroh_p2 <= 1'b0;
      last_p1  <= 1'b0;    last_p2  <= 1'b0;  last_p3 <= 1'b0;
      sum_p1   <= SUM_F;   sum_p2   <= SUM_F; sum_p3  <= SUM_F;
    end
    else begin
      op_p1    <= op_now;                         op_p2    <= op_p1;
      selh_p1  <= sel_h;                          selh_p2  <= selh_p1;
      zeroh_p1 <= first_step && (state == GATES); zeroh_p2 <= zeroh_p1;
      last_p1  <= last_row;                       last_p2  <= last_p1;  last_p3 <= last_p2;
      sum_p1   <= gate;                           sum_p2   <= sum_p1;   sum_p3  <= sum_p2;
    end
  end

  vec_mem #(.W(9), .DEPTH(N_STEPS*N_IN)) u_xmem (
    .clk (clk), .wr_en (x_wr_en), .wr_addr (x_wr_addr), .wr_data (x_wr_data),
    .rd_addr (x_addr), .rd_data (x_rd)
  );

  vec_mem #(.W(9), .DEPTH(N_HID)) u_hmem (
    .clk (clk), .wr_en (h_wr_en), .wr_addr (h_wr_addr), .wr_data (h_new),
    .rd_addr (h_addr), .rd_data (h_rd)
  );

  always_comb begin
    if      (!selh_p2) x_npe = x_rd;
    else if (zeroh_p2) x_npe = '0;            // step 0: the previous h is 0
    else               x_npe = h_rd;
  end

  // ---------------------------------------------------------------------------
  // Weight memory, NPEs and SR chain
  // last_p3 is the first cycle in which acc holds the finished sums. The next gate's BIAS_HI is in
  // the NPEs at that moment and leaves acc alone, so the copy to SR costs no extra cycle.
  // ---------------------------------------------------------------------------
  logic [N_HID*8-1:0]          w_row;
  logic [N_HID-1:0][ACC_W-1:0] sr_all;        // SR of every NPE
  logic signed [ACC_W-1:0]     sr0;           // end of the chain
  logic [1:0]                  sr_op;
  logic [HW-1:0]               cj;            // element index at the end of the chain

  assign sr_op      = last_p3 ? SR_LOAD : (chain_on ? SR_SHIFT : SR_HOLD);
  assign chain_last = chain_on && (cj == ((chain_sum == SUM_OUT) ? HW'(N_OUT-1) : HW'(N_HID-1)));

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      chain_on  <= 1'b0;
      chain_sum <= SUM_F;
      cj        <= '0;
    end
    else if (last_p3) begin                   // SR is loaded: element 0 comes out next cycle
      chain_on  <= 1'b1;
      chain_sum <= sum_p3;
      cj        <= '0;
    end
    else if (chain_on) begin
      cj <= cj + 1'b1;
      if (chain_last) chain_on <= 1'b0;
    end
  end

  weight_mem #(.N_NPE(N_HID), .DEPTH(DEPTH)) u_wmem (
    .clk     (clk),
    .wr_en   (w_wr_en),
    .wr_addr (w_wr_addr),
    .wr_data (w_wr_data),
    .rd_addr (w_addr),
    .rd_data (w_row)
  );

  genvar n;
  generate
    for (n = 0; n < N_HID; n++) begin : g_npe
      logic signed [ACC_W-1:0] acc_n;
      logic signed [ACC_W-1:0] sr_n;
      logic signed [ACC_W-1:0] sr_in_n;

      if (n == N_HID-1) begin : g_last
        assign sr_in_n = '0;
      end
      else begin : g_mid
        assign sr_in_n = sr_all[n+1];
      end

      npe #(.ACC_W(ACC_W)) u_npe (
        .clk    (clk),
        .rst_n  (rst_n),
        .acc_op (op_p2),
        .sr_op  (sr_op),
        .x      (x_npe),
        .w      (w_row[8*n +: 8]),
        .sr_in  (sr_in_n),
        .acc    (acc_n),
        .sr     (sr_n)
      );

      assign sr_all[n] = sr_n;
    end
  endgenerate

  assign sr0       = sr_all[0];
  assign out_valid = chain_on && (chain_sum == SUM_OUT);
  assign out_data  = sr0;

  // ---------------------------------------------------------------------------
  // AFB: fed by the chain (gates) or by the c memory (TANH pass, 2 cycles after its address)
  // ---------------------------------------------------------------------------
  logic                    tanh_p1, tanh_p2;  // TANH pass, delayed to meet the c value
  logic [HW-1:0]           tj_p1, tj_p2;
  logic signed [15:0]      c_rd;
  logic                    afb_in_valid;
  logic signed [ACC_W-1:0] afb_in;
  logic [3:0]              afb_shift;
  logic                    afb_tanh;
  logic                    afb_valid;
  logic signed [8:0]       afb_y;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      tanh_p1 <= 1'b0; tanh_p2 <= 1'b0; tj_p1 <= '0; tj_p2 <= '0;
    end
    else begin
      tanh_p1 <= (state == TANH); tj_p1 <= tj;
      tanh_p2 <= tanh_p1;         tj_p2 <= tj_p1;
    end
  end

  assign afb_in_valid = tanh_p2 || (chain_on && chain_sum != SUM_OUT);
  assign afb_in       = tanh_p2 ? ACC_W'(c_rd) : sr0;
  assign afb_tanh     = tanh_p2 || (chain_sum == SUM_G);

  always_comb begin
    if (tanh_p2) afb_shift = SHIFT_TANH_C;
    else begin
      case (chain_sum)
        SUM_F:   afb_shift = shift_cfg[3:0];
        SUM_I:   afb_shift = shift_cfg[7:4];
        SUM_O:   afb_shift = shift_cfg[11:8];
        default: afb_shift = shift_cfg[15:12];
      endcase
    end
  end

  afb #(.ACC_W(ACC_W)) u_afb (
    .clk       (clk),
    .rst_n     (rst_n),
    .in_valid  (afb_in_valid),
    .in_data   (afb_in),
    .shift     (afb_shift),
    .tanh_mode (afb_tanh),
    .out_valid (afb_valid),
    .out_data  (afb_y)
  );

  // Element index and meaning of the AFB output (AFB latency = 2). f, i, o and c are read in the cycle
  // the value enters the AFB and also take 2 cycles, so everything reaches cell_unit together.
  logic [HW-1:0]     el_now, el_p1, el_p2, el_p3, el_p4;
  logic [2:0]        what_p1, what_p2;        // SUM_* of the AFB output
  logic              pass_p1, pass_p2;        // the AFB output is tanh(c)
  logic              cell_valid;
  logic              czero_p1, czero_p2;

  assign el_now = tanh_p2 ? tj_p2 : cj;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      el_p1      <= '0;   el_p2    <= '0; el_p3 <= '0; el_p4 <= '0;
      what_p1    <= SUM_F; what_p2  <= SUM_F;
      pass_p1    <= 1'b0; pass_p2  <= 1'b0;
      czero_p1   <= 1'b0; czero_p2 <= 1'b0;
    end
    else begin
      el_p1      <= el_now;     el_p2    <= el_p1; el_p3 <= el_p2; el_p4 <= el_p3;
      what_p1    <= chain_sum;  what_p2  <= what_p1;
      pass_p1    <= tanh_p2;    pass_p2  <= pass_p1;
      czero_p1   <= first_step; czero_p2 <= czero_p1;
    end
  end

  assign cell_valid = afb_valid && (pass_p2 || what_p2 == SUM_G);

  // ---------------------------------------------------------------------------
  // Memories for f, i, o and c, and the cell update
  // ---------------------------------------------------------------------------
  logic               gate_wr;
  logic [7:0]         f_rd, i_rd, o_rd;
  logic signed [15:0] c_old, c_new;
  logic               c_wr_en;

  assign gate_wr = afb_valid && !pass_p2;

  vec_mem #(.W(8), .DEPTH(N_HID)) u_fmem (
    .clk (clk), .wr_en (gate_wr && what_p2 == SUM_F), .wr_addr (el_p2), .wr_data (afb_y[7:0]),
    .rd_addr (el_now), .rd_data (f_rd)
  );

  vec_mem #(.W(8), .DEPTH(N_HID)) u_imem (
    .clk (clk), .wr_en (gate_wr && what_p2 == SUM_I), .wr_addr (el_p2), .wr_data (afb_y[7:0]),
    .rd_addr (el_now), .rd_data (i_rd)
  );

  vec_mem #(.W(8), .DEPTH(N_HID)) u_omem (
    .clk (clk), .wr_en (gate_wr && what_p2 == SUM_O), .wr_addr (el_p2), .wr_data (afb_y[7:0]),
    .rd_addr (el_now), .rd_data (o_rd)
  );

  // c is read twice per step: the old value while g comes out, the new value in the TANH pass
  vec_mem #(.W(16), .DEPTH(N_HID)) u_cmem (
    .clk (clk), .wr_en (c_wr_en), .wr_addr (el_p4), .wr_data (c_new),
    .rd_addr ((state == TANH) ? tj : cj), .rd_data (c_rd)
  );

  assign c_old = czero_p2 ? 16'sd0 : c_rd;    // step 0: the previous c is 0

  cell_unit u_cell (
    .clk      (clk),
    .rst_n    (rst_n),
    .in_valid (cell_valid),
    .op_h     (pass_p2),
    .f        (f_rd),
    .i        (i_rd),
    .o        (o_rd),
    .c        (c_old),
    .gt       (afb_y),
    .c_valid  (c_wr_en),
    .c_new    (c_new),
    .h_valid  (h_wr_en),
    .h_new    (h_new)
  );

  assign h_wr_addr = el_p4;
  assign h_done    = h_wr_en && (el_p4 == HW'(N_HID-1));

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
