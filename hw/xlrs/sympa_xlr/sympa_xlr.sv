// sympa_xlr.sv - K5-XBOX wrapper around sympa_core (spec section 8)
// Port list, host-register handling and mem_intf handshake copied from xmemcpy_ref.sv.
//
// Commands (software writes START):
//   START = 1 : load weights. Reads W_NROWS rows of 64 bytes from XMEM at W_ADDR (byte i of a row = lane i,
//               two 32-byte reads per row) and writes them to weight rows W_ROW0, W_ROW0+1, ...
//   START = 2 : run one inference. Reads the 784 input bytes (Q1.7) from XMEM at IMG_ADDR, 32 per read,
//               and streams them into sympa_core; writes the 10 logits as int32 (little endian) to OUT_ADDR.
// When the command finishes: DONE bit 0 = 1 (cleared when software reads it), RESULT = class, CYCLES = core cycles.

import xbox_def_pkg::*;

module sympa_xlr (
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

  // Register indexes, must match sympa_xlr.c (spec section 8 register map)
  enum {
    IMG_ADDR_REG_IDX = 0,   // W : XMEM address of the 784 input bytes
    W_ADDR_REG_IDX   = 1,   // W : XMEM address of the weight rows
    W_ROW0_REG_IDX   = 2,   // W : first weight-memory row to write
    W_NROWS_REG_IDX  = 3,   // W : number of rows to load
    OUT_ADDR_REG_IDX = 4,   // W : XMEM address for the 10 logits (40 bytes)
    START_REG_IDX    = 5,   // W : 1 = load weights, 2 = run one inference
    DONE_REG_IDX     = 6,   // R : bit 0 = command finished, cleared on read
    RESULT_REG_IDX   = 7,   // R : class 0 .. 9
    CYCLES_REG_IDX   = 8    // R : sympa_core cycles of the last inference
  } regs_idx;

  localparam int N_IN  = 784;
  localparam int N_HID = 64;
  localparam int N_OUT = 10;
  localparam int ACC_W = 25;
  localparam int LINE  = BYTES_PER_XMEM_LINE;   // 32 bytes per XMEM read/write

  //========================================================================================================
  // Host registers
  //========================================================================================================

  // The command is taken one cycle after the write pulse, so host_regs already holds the new value
  // (same as sigmoid_57)
  logic start_pulse_q;
  logic cmd_load, cmd_run;
  logic clear_done_on_read;
  logic cmd_done;                               // high while the finished command waits for SW

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) start_pulse_q <= 1'b0;
    else        start_pulse_q <= host_regs_valid_pulse[START_REG_IDX];
  end

  assign cmd_load           = start_pulse_q && (host_regs[START_REG_IDX][1:0] == 2'd1);
  assign cmd_run            = start_pulse_q && (host_regs[START_REG_IDX][1:0] == 2'd2);
  assign clear_done_on_read = host_regs_read_pulse[DONE_REG_IDX];

  // Read-back registers (pre-sampled, then registered, as in xmemcpy_ref).
  // DONE bit 0 is 1 while the finished command waits; the SW read that sees the 1 clears it,
  // so the next command starts with DONE = 0.
  logic [XBOX_NUM_REGS-1:0][31:0] host_regs_data_out_ps;   // pre-sampled
  logic [7:0]  result_q;
  logic [31:0] cycles_q;
  logic        leave_fin;

  assign leave_fin = cmd_done && clear_done_on_read && host_regs_data_out[DONE_REG_IDX][0];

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
  // sympa_core
  //========================================================================================================
  logic                    core_wr_en;
  logic [9:0]              core_wr_addr;
  logic [N_HID*8-1:0]      core_wr_data;
  logic                    core_start;
  logic                    core_busy, core_done;
  logic [31:0]             core_cycles;
  logic                    core_in_valid, core_in_ready;
  logic [7:0]              core_in_data;
  logic                    core_out_valid;
  logic signed [ACC_W-1:0] core_out_data;
  logic                    core_argmax_valid;
  logic [7:0]              core_argmax_idx;

  sympa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .DEPTH(1024), .ACC_W(ACC_W), .SHIFT(9)) u_core (
    .clk          (clk),
    .rst_n        (rst_n),
    .wr_en        (core_wr_en),
    .wr_addr      (core_wr_addr),
    .wr_data      (core_wr_data),
    .start        (core_start),
    .busy         (core_busy),
    .done         (core_done),
    .cycles       (core_cycles),
    .in_valid     (core_in_valid),
    .in_ready     (core_in_ready),
    .in_data      (core_in_data),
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
    I_RD,         // read the next 32 input bytes
    I_FEED,       // stream them into sympa_core, one per cycle
    I_WAIT,       // wait for sympa_core done
    O_WR1,        // write logits 0 .. 7 (32 bytes)
    O_WR2,        // write logits 8 .. 9 (8 bytes)
    FIN           // DONE set, wait for SW to read it
  } state_t;

  state_t state;

  logic [XMEM_ADDR_WIDTH-1:0] img_addr, w_addr, out_addr;   // sampled at the command
  logic [9:0]                 w_row0, w_nrows, r;           // weight rows: first, count, current
  logic [LINE-1:0][7:0]       lo_q, hi_q;                   // the two halves of a weight row
  logic [LINE-1:0][7:0]       line_q;                       // 32 input bytes
  logic [4:0]                 b;                            // byte index inside line_q
  logic [9:0]                 k;                            // input index 0 .. 783
  logic [N_OUT-1:0][31:0]     logits_q;                     // the 10 logits, sign-extended to 32 bits
  logic [3:0]                 n_logit;                      // logits received so far

  logic [XMEM_ADDR_WIDTH-1:0] rd_addr_now;
  logic [5:0]                 rd_size_now;
  logic                       last_byte, line_end;

  assign last_byte = (k == N_IN-1);
  assign line_end  = (b == 5'(LINE-1));

  // Read address and size of the current state (the last input read has 784 - 24*32 = 16 bytes)
  always_comb begin
    rd_addr_now = '0;
    rd_size_now = 6'(LINE);
    case (state)
      W_RD_LO: rd_addr_now = w_addr + XMEM_ADDR_WIDTH'(64 * r);
      W_RD_HI: rd_addr_now = w_addr + XMEM_ADDR_WIDTH'(64 * r + 32);
      I_RD:    begin
                 rd_addr_now = img_addr + XMEM_ADDR_WIDTH'(k);
                 rd_size_now = (N_IN - k >= LINE) ? 6'(LINE) : 6'(N_IN - k);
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
    mem_intf_write.mem_size_bytes = (state == O_WR2) ? 6'd8 : 6'(LINE);
    mem_intf_write.mem_data       = (state == O_WR2) ? {{(LINE-8){8'h00}}, logits_q[9:8]}
                                                     : logits_q[7:0];   // straight from registers

    core_wr_en    = (state == W_WR);
    core_wr_addr  = w_row0 + r;
    core_wr_data  = {hi_q, lo_q};
    core_in_valid = (state == I_FEED);
    core_in_data  = line_q[b];

    case (state)
      W_RD_LO, W_RD_HI, I_RD: mem_intf_read.mem_req  = !mem_intf_read.mem_valid;   // hold until valid
      O_WR1, O_WR2:           mem_intf_write.mem_req = !mem_intf_write.mem_ack;    // hold until ack
      default: ;
    endcase
  end

  assign core_start = cmd_run && (state == IDLE);
  assign cmd_done   = (state == FIN);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state    <= IDLE;
      img_addr <= '0; w_addr <= '0; out_addr <= '0;
      w_row0   <= '0; w_nrows <= '0; r <= '0;
      lo_q     <= '0; hi_q <= '0; line_q <= '0;
      b        <= '0; k <= '0;
      logits_q <= '0; n_logit <= '0;
      result_q <= '0; cycles_q <= '0;
    end
    else begin
      // collect the logits as sympa_core sends them
      if (core_out_valid) begin
        logits_q[n_logit] <= 32'(core_out_data);              // sign-extended
        n_logit           <= n_logit + 1'b1;
      end

      case (state)
        IDLE: begin
          img_addr <= host_regs[IMG_ADDR_REG_IDX][XMEM_ADDR_WIDTH-1:0];
          w_addr   <= host_regs[W_ADDR_REG_IDX][XMEM_ADDR_WIDTH-1:0];
          out_addr <= host_regs[OUT_ADDR_REG_IDX][XMEM_ADDR_WIDTH-1:0];
          w_row0   <= host_regs[W_ROW0_REG_IDX][9:0];
          w_nrows  <= host_regs[W_NROWS_REG_IDX][9:0];
          r        <= '0;
          k        <= '0;
          n_logit  <= '0;
          if (cmd_load)     state <= W_RD_LO;
          else if (cmd_run) state <= I_RD;
        end
        W_RD_LO: if (mem_intf_read.mem_valid) begin lo_q <= mem_intf_read.mem_data; state <= W_RD_HI; end
        W_RD_HI: if (mem_intf_read.mem_valid) begin hi_q <= mem_intf_read.mem_data; state <= W_WR;    end
        W_WR: begin
          r <= r + 1'b1;
          state <= (r == w_nrows - 1'b1) ? FIN : W_RD_LO;
        end
        I_RD: if (mem_intf_read.mem_valid) begin line_q <= mem_intf_read.mem_data; b <= '0; state <= I_FEED; end
        I_FEED: if (core_in_ready) begin                       // byte k accepted this cycle
          k <= k + 1'b1;
          b <= b + 1'b1;
          if (last_byte)     state <= I_WAIT;
          else if (line_end) state <= I_RD;
        end
        I_WAIT: if (core_done) begin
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
