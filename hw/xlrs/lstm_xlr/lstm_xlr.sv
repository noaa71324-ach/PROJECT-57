// lstm_xlr.sv - K5-XBOX wrapper around lstm_core (spec section 8)
// Port list, host-register handling and mem_intf handshake as in sympa_xlr.sv (from xmemcpy_ref.sv).
//
// Commands (software writes START):
//   START = 1 : load weights. Reads W_NROWS rows of 64 bytes from XMEM at W_ADDR (byte i of a row = lane i,
//               two 32-byte reads per row) and writes them to weight rows W_ROW0, W_ROW0+1, ...
//   START = 2 : run one recording. Reads its 490 MFCC values (int16, little endian, step by step) from XMEM
//               at IN_ADDR into the input memory, runs lstm_core, and writes the 12 logits as int32
//               (little endian) to OUT_ADDR. SHIFT_CFG must be set before (0x8989 for our weights).
// When the command finishes: DONE bit 0 = 1 (cleared when software reads it), RESULT = class, CYCLES = core cycles.

import xbox_def_pkg::*;

module lstm_xlr (
  input        clk,
  input        rst_n,

  // Command Status Register Interface
  input        [XBOX_NUM_REGS-1:0][31:0] host_regs,               // register values as last written by SW
  input  logic [XBOX_NUM_REGS-1:0]       host_regs_valid_pulse,   // one-cycle pulse when SW writes a register
  output logic [XBOX_NUM_REGS-1:0][31:0] host_regs_data_out,      // what SW reads, when host_regs_valid_out is set
  output logic [XBOX_NUM_REGS-1:0]       host_regs_valid_out,
  input  logic [XBOX_NUM_REGS-1:0]       host_regs_read_pulse,    // one-cycle pulse when SW reads a register

  mem_intf_read.client_read   mem_intf_read,
  mem_intf_write.client_write mem_intf_write
);

  // Register indexes, must match lstm_xlr.c (spec section 8 register map)
  enum {
    IN_ADDR_REG_IDX   = 0,  // W : XMEM address of the recording (490 int16 = 980 bytes)
    W_ADDR_REG_IDX    = 1,  // W : XMEM address of the weight rows
    W_ROW0_REG_IDX    = 2,  // W : first weight-memory row to write
    W_NROWS_REG_IDX   = 3,  // W : number of rows to load
    OUT_ADDR_REG_IDX  = 4,  // W : XMEM address for the 12 logits (48 bytes)
    START_REG_IDX     = 5,  // W : 1 = load weights, 2 = run one recording
    DONE_REG_IDX      = 6,  // R : bit 0 = command finished, cleared on read
    RESULT_REG_IDX    = 7,  // R : class 0 .. 11
    CYCLES_REG_IDX    = 8,  // R : lstm_core cycles of the last recording
    SHIFT_CFG_REG_IDX = 9   // W : requantize shifts, f = [3:0], i = [7:4], o = [11:8], g = [15:12]
  } regs_idx;

  localparam int N_IN    = 10;
  localparam int N_HID   = 64;
  localparam int N_OUT   = 12;
  localparam int N_STEPS = 49;
  localparam int N_VAL   = N_STEPS*N_IN;         // 490 values per recording
  localparam int ACC_W   = 25;
  localparam int LINE    = BYTES_PER_XMEM_LINE;  // 32 bytes per XMEM read/write

  //========================================================================================================
  // Host registers
  //========================================================================================================

  // The command is taken one cycle after the write pulse, so host_regs already holds the new value
  logic start_pulse_q;
  logic cmd_load, cmd_run;
  logic cmd_done;                               // high while the finished command waits for SW

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) start_pulse_q <= 1'b0;
    else        start_pulse_q <= host_regs_valid_pulse[START_REG_IDX];
  end

  assign cmd_load = start_pulse_q && (host_regs[START_REG_IDX][1:0] == 2'd1);
  assign cmd_run  = start_pulse_q && (host_regs[START_REG_IDX][1:0] == 2'd2);

  // Read-back registers (pre-sampled, then registered, as in xmemcpy_ref).
  // DONE bit 0 is 1 while the finished command waits; the SW read that sees the 1 clears it,
  // so the next command starts with DONE = 0.
  logic [XBOX_NUM_REGS-1:0][31:0] host_regs_data_out_ps;   // pre-sampled
  logic [7:0]  result_q;
  logic [31:0] cycles_q;
  logic        leave_fin;

  assign leave_fin = cmd_done && host_regs_read_pulse[DONE_REG_IDX] && host_regs_data_out[DONE_REG_IDX][0];

  always_comb begin
    host_regs_data_out_ps = host_regs_data_out;
    host_regs_data_out_ps[DONE_REG_IDX][0] = cmd_done && !leave_fin;
    host_regs_data_out_ps[RESULT_REG_IDX] = {24'b0, result_q};
    host_regs_data_out_ps[CYCLES_REG_IDX] = cycles_q;
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) host_regs_data_out <= '0;
    else        host_regs_data_out <= host_regs_data_out_ps;
  end

  always_comb begin
    host_regs_valid_out = '0;
    host_regs_valid_out[DONE_REG_IDX]   = host_regs_data_out[DONE_REG_IDX][0];
    host_regs_valid_out[RESULT_REG_IDX] = 1'b1;
    host_regs_valid_out[CYCLES_REG_IDX] = 1'b1;
  end

  //========================================================================================================
  // lstm_core
  //========================================================================================================
  logic                    core_w_wr_en;
  logic [8:0]              core_w_wr_addr;
  logic [N_HID*8-1:0]      core_w_wr_data;
  logic                    core_x_wr_en;
  logic [8:0]              core_x_wr_addr;
  logic signed [8:0]       core_x_wr_data;
  logic [15:0]             shift_cfg;
  logic                    core_start;
  logic                    core_busy, core_done;
  logic [31:0]             core_cycles;
  logic                    core_out_valid;
  logic signed [ACC_W-1:0] core_out_data;
  logic                    core_argmax_valid;
  logic [7:0]              core_argmax_idx;

  lstm_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .N_STEPS(N_STEPS), .DEPTH(512), .ACC_W(ACC_W)) u_core (
    .clk          (clk),
    .rst_n        (rst_n),
    .w_wr_en      (core_w_wr_en),
    .w_wr_addr    (core_w_wr_addr),
    .w_wr_data    (core_w_wr_data),
    .x_wr_en      (core_x_wr_en),
    .x_wr_addr    (core_x_wr_addr),
    .x_wr_data    (core_x_wr_data),
    .shift_cfg    (shift_cfg),
    .start        (core_start),
    .busy         (core_busy),
    .done         (core_done),
    .cycles       (core_cycles),
    .out_valid    (core_out_valid),
    .out_data     (core_out_data),
    .argmax_valid (core_argmax_valid),
    .argmax_idx   (core_argmax_idx)
  );

  //========================================================================================================
  // Wrapper state machine
  //========================================================================================================
  typedef enum logic [3:0] {
    IDLE,
    W_RD_LO,      // read bytes  0 .. 31 of a weight row (lanes 0 .. 31)
    W_RD_HI,      // read bytes 32 .. 63 (lanes 32 .. 63)
    W_WR,         // write the row into the weight memory
    I_RD,         // read the next 16 input values (32 bytes)
    I_STORE,      // write them into the input memory, one per cycle
    RUN,          // one-cycle start pulse to lstm_core
    WAIT,         // wait for lstm_core done
    O_WR1,        // write logits 0 .. 7 (32 bytes)
    O_WR2,        // write logits 8 .. 11 (16 bytes)
    FIN           // DONE set, wait for SW to read it
  } state_t;

  state_t state;

  logic [XMEM_ADDR_WIDTH-1:0] in_addr, w_addr, out_addr;    // sampled at the command
  logic [8:0]                 w_row0, w_nrows, r;           // weight rows: first, count, current
  logic [LINE-1:0][7:0]       lo_q, hi_q;                   // the two halves of a weight row
  logic [LINE/2-1:0][15:0]    line_q;                       // 16 input values
  logic [8:0]                 k;                            // input value index 0 .. 489
  logic [15:0]                x_val;                        // input value k
  logic [N_OUT-1:0][31:0]     logits_q;                     // the 12 logits, sign-extended to 32 bits
  logic [3:0]                 n_logit;                      // logits received so far

  logic [XMEM_ADDR_WIDTH-1:0] rd_addr_now;
  logic [5:0]                 rd_size_now;

  // Read address and size of the current state (the last input read has 490 - 30*16 = 10 values = 20 bytes)
  always_comb begin
    rd_addr_now = '0;
    rd_size_now = 6'(LINE);
    case (state)
      W_RD_LO: rd_addr_now = w_addr + XMEM_ADDR_WIDTH'(64 * r);
      W_RD_HI: rd_addr_now = w_addr + XMEM_ADDR_WIDTH'(64 * r + 32);
      I_RD:    begin
                 rd_addr_now = in_addr + XMEM_ADDR_WIDTH'(2 * k);
                 rd_size_now = (N_VAL - k >= LINE/2) ? 6'(LINE) : 6'(2 * (N_VAL - k));
               end
      default: ;
    endcase
  end

  // Memory interfaces and core inputs (combinational, like xmemcpy_ref)
  always_comb begin
    mem_intf_read.mem_req         = 1'b0;
    mem_intf_read.mem_start_addr  = rd_addr_now;
    mem_intf_read.mem_size_bytes  = rd_size_now;

    mem_intf_write.mem_req        = 1'b0;
    mem_intf_write.mem_start_addr = (state == O_WR2) ? out_addr + XMEM_ADDR_WIDTH'(32) : out_addr;
    mem_intf_write.mem_size_bytes = (state == O_WR2) ? 6'd16 : 6'(LINE);
    mem_intf_write.mem_data       = (state == O_WR2) ? {{(LINE-16){8'h00}}, logits_q[11:8]}
                                                     : logits_q[7:0];   // straight from registers

    case (state)
      W_RD_LO, W_RD_HI, I_RD: mem_intf_read.mem_req  = !mem_intf_read.mem_valid;   // hold until valid
      O_WR1, O_WR2:           mem_intf_write.mem_req = !mem_intf_write.mem_ack;    // hold until ack
      default: ;
    endcase
  end

  assign core_w_wr_en   = (state == W_WR);
  assign core_w_wr_addr = w_row0 + r;
  assign core_w_wr_data = {hi_q, lo_q};
  assign core_x_wr_en   = (state == I_STORE);
  assign core_x_wr_addr = k;
  assign x_val          = line_q[k[3:0]];
  assign core_x_wr_data = x_val[8:0];                       // -128 .. 128 fits in 9 bits
  assign core_start     = (state == RUN);
  assign cmd_done       = (state == FIN);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state     <= IDLE;
      in_addr   <= '0; w_addr <= '0; out_addr <= '0;
      w_row0    <= '0; w_nrows <= '0; r <= '0;
      lo_q      <= '0; hi_q <= '0; line_q <= '0;
      k         <= '0;
      shift_cfg <= '0;
      logits_q  <= '0; n_logit <= '0;
      result_q  <= '0; cycles_q <= '0;
    end
    else begin
      // collect the logits as lstm_core sends them
      if (core_out_valid) begin
        logits_q[n_logit] <= 32'(core_out_data);              // sign-extended
        n_logit           <= n_logit + 1'b1;
      end

      case (state)
        IDLE: begin
          in_addr   <= host_regs[IN_ADDR_REG_IDX][XMEM_ADDR_WIDTH-1:0];
          w_addr    <= host_regs[W_ADDR_REG_IDX][XMEM_ADDR_WIDTH-1:0];
          out_addr  <= host_regs[OUT_ADDR_REG_IDX][XMEM_ADDR_WIDTH-1:0];
          w_row0    <= host_regs[W_ROW0_REG_IDX][8:0];
          w_nrows   <= host_regs[W_NROWS_REG_IDX][8:0];
          shift_cfg <= host_regs[SHIFT_CFG_REG_IDX][15:0];
          r         <= '0;
          k         <= '0;
          n_logit   <= '0;
          if (cmd_load)     state <= W_RD_LO;
          else if (cmd_run) state <= I_RD;
        end
        W_RD_LO: if (mem_intf_read.mem_valid) begin lo_q <= mem_intf_read.mem_data; state <= W_RD_HI; end
        W_RD_HI: if (mem_intf_read.mem_valid) begin hi_q <= mem_intf_read.mem_data; state <= W_WR;    end
        W_WR: begin
          r     <= r + 1'b1;
          if (r == w_nrows - 1'b1) state <= FIN;
          else                     state <= W_RD_LO;
        end
        I_RD: if (mem_intf_read.mem_valid) begin line_q <= mem_intf_read.mem_data; state <= I_STORE; end
        I_STORE: begin                                        // value k goes into the input memory
          k <= k + 1'b1;
          if (k == 9'(N_VAL-1))    state <= RUN;
          else if (k[3:0] == 4'hF) state <= I_RD;
        end
        RUN:  state <= WAIT;                                  // done of the previous run drops here
        WAIT: if (core_done) begin
          result_q <= core_argmax_idx;
          cycles_q <= core_cycles;
          state    <= O_WR1;
        end
        O_WR1: if (mem_intf_write.mem_ack) state <= O_WR2;
        O_WR2: if (mem_intf_write.mem_ack) state <= FIN;
        // leave only after SW has read DONE = 1 (a read in the first FIN cycle still saw 0)
        FIN:   if (leave_fin) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end

endmodule
