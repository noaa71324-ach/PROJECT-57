// tb_lstm_xlr.sv - the K5-XBOX wrapper with a model of the platform: XMEM, mem_intf and host registers
// Does what the C program will do:
//   1. put the 370 weight rows in XMEM (byte i of a row = lane i), START = 1, wait for DONE
//   2. for N_TEST recordings: put the 490 values in XMEM as int16, START = 2, wait for DONE,
//      check RESULT, CYCLES and the 12 logits the wrapper wrote to XMEM (int32, little endian)
`timescale 1ns/1ps

import xbox_def_pkg::*;

module tb_lstm_xlr;

  localparam int N_VAL   = 490;
  localparam int N_OUT   = 12;
  localparam int ROWS    = 370;
  localparam int N_TEST  = 4;
  localparam int MEM_LAT = 3;                 // cycles from mem_req to mem_valid / mem_ack (a guess)
  localparam int EXP_CYCLES = 21691;          // explained in tb_lstm_core.sv

  // XMEM layout (offsets from 0x40000000), the same as the C program will use
  localparam int W_OFS   = 16'h0000;          // 370 x 64 = 23,680 bytes
  localparam int IN_OFS  = 16'h6000;          // recordings, 1,024 bytes apart
  localparam int OUT_OFS = 16'hF000;          // results, 64 bytes apart
  localparam int XBASE   = 32'h4000_0000;

  // register indexes (same as lstm_xlr.sv)
  localparam int IN_ADDR = 0, W_ADDR = 1, W_ROW0 = 2, W_NROWS = 3, OUT_ADDR = 4,
                 START = 5, DONE = 6, RESULT = 7, CYCLES = 8, SHIFT_CFG = 9;

  logic clk   = 0;
  logic rst_n = 0;

  logic [XBOX_NUM_REGS-1:0][31:0] host_regs             = '0;
  logic [XBOX_NUM_REGS-1:0]       host_regs_valid_pulse = '0;
  logic [XBOX_NUM_REGS-1:0][31:0] host_regs_data_out;
  logic [XBOX_NUM_REGS-1:0]       host_regs_valid_out;
  logic [XBOX_NUM_REGS-1:0]       host_regs_read_pulse  = '0;

  mem_intf_read  mem_rd ();
  mem_intf_write mem_wr ();

  lstm_xlr dut (
    .clk                   (clk),
    .rst_n                 (rst_n),
    .host_regs             (host_regs),
    .host_regs_valid_pulse (host_regs_valid_pulse),
    .host_regs_data_out    (host_regs_data_out),
    .host_regs_valid_out   (host_regs_valid_out),
    .host_regs_read_pulse  (host_regs_read_pulse),
    .mem_intf_read         (mem_rd),
    .mem_intf_write        (mem_wr)
  );

  always #10 clk = ~clk;   // 50 MHz

  // ---------------------------------------------------------------------------
  // XMEM model: 64 KB, answers a request MEM_LAT cycles later
  // ---------------------------------------------------------------------------
  logic [7:0] xmem [65536];

  int rd_wait = 0, wr_wait = 0;
  bit rd_busy = 0, wr_busy = 0;

  always @(posedge clk) begin
    mem_rd.mem_valid <= 1'b0;
    if (rd_busy) begin
      if (rd_wait == 0) begin
        for (int i = 0; i < 32; i++)
          mem_rd.mem_data[i] <= (i < mem_rd.mem_size_bytes) ? xmem[16'(mem_rd.mem_start_addr + i)] : 8'h00;
        mem_rd.mem_valid <= 1'b1;
        rd_busy = 0;
      end
      else rd_wait--;
    end
    else if (mem_rd.mem_req && !mem_rd.mem_valid) begin
      rd_busy = 1;
      rd_wait = MEM_LAT - 1;
    end
  end

  always @(posedge clk) begin
    mem_wr.mem_ack <= 1'b0;
    if (wr_busy) begin
      if (wr_wait == 0) begin
        for (int i = 0; i < 32; i++)
          if (i < mem_wr.mem_size_bytes) xmem[16'(mem_wr.mem_start_addr + i)] = mem_wr.mem_data[i];
        mem_wr.mem_ack <= 1'b1;
        wr_busy = 0;
      end
      else wr_wait--;
    end
    else if (mem_wr.mem_req && !mem_wr.mem_ack) begin
      wr_busy = 1;
      wr_wait = MEM_LAT - 1;
    end
  end

  // ---------------------------------------------------------------------------
  // Host register model (like the C macros): the pulse comes first, the value one cycle later
  // (the slower of the two possible orders, so the wrapper must not read the value with the pulse)
  // ---------------------------------------------------------------------------
  task automatic write_reg(input int idx, input logic [31:0] val);
    host_regs_valid_pulse[idx] = 1'b1;
    @(posedge clk); #1;
    host_regs_valid_pulse[idx] = 1'b0;
    host_regs[idx] = val;
    repeat (3) @(posedge clk); #1;            // APB is slow
  endtask

  task automatic read_reg(input int idx, output logic [31:0] val);
    val = host_regs_valid_out[idx] ? host_regs_data_out[idx] : host_regs[idx];
    host_regs_read_pulse[idx] = 1'b1;
    @(posedge clk); #1;
    host_regs_read_pulse[idx] = 1'b0;
    repeat (3) @(posedge clk); #1;
  endtask

  // Poll DONE like the C program; returns the number of polls
  task automatic wait_done(output int polls);
    logic [31:0] v;
    polls = 0;
    v = 0;
    while (v[0] == 1'b0) begin
      read_reg(DONE, v);
      polls++;
      if (polls > 20000) begin $display("FAIL: timeout waiting for DONE"); $finish; end
    end
  endtask

  // ---------------------------------------------------------------------------
  // Test
  // ---------------------------------------------------------------------------
  logic [511:0] wrows [ROWS];
  logic [15:0]  xin   [100*N_VAL];
  logic [31:0]  glog  [100*N_OUT];
  logic [3:0]   gpred [100];
  int errors = 0;
  int polls, bad, in_a, out_a, got;
  logic [31:0] v, result, cyc;

  initial begin
    $readmemh("data/weights.hex", wrows);
    $readmemh("data/golden_input.mem", xin);
    $readmemh("data/golden_logits.mem", glog);
    $readmemh("data/golden_pred.mem", gpred);
    for (int a = 0; a < 65536; a++) xmem[a] = 8'hEE;        // so a missing or extra write shows up

    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    repeat (2) @(posedge clk); #1;

    // 1. weights and all recordings into XMEM, then START = 1
    for (int r = 0; r < ROWS; r++)
      for (int j = 0; j < 64; j++) xmem[W_OFS + 64*r + j] = wrows[r][8*j +: 8];
    for (int n = 0; n < N_TEST; n++)
      for (int a = 0; a < N_VAL; a++) begin
        xmem[IN_OFS + 1024*n + 2*a]     = xin[n*N_VAL + a][7:0];
        xmem[IN_OFS + 1024*n + 2*a + 1] = xin[n*N_VAL + a][15:8];
      end

    write_reg(W_ADDR,  XBASE + W_OFS);
    write_reg(W_ROW0,  0);
    write_reg(W_NROWS, ROWS);
    write_reg(SHIFT_CFG, 32'h0000_8989);
    write_reg(START,   1);
    wait_done(polls);
    $display("ok    weight load: DONE after %0d polls", polls);
    read_reg(DONE, v);
    if (v[0] !== 1'b0) begin $display("FAIL  DONE still 1 after it was read"); errors++; end
    else $display("ok    DONE cleared after it was read");

    // 2. recordings
    for (int n = 0; n < N_TEST; n++) begin
      in_a  = IN_OFS  + 1024*n;
      out_a = OUT_OFS + 64*n;
      write_reg(IN_ADDR,  XBASE + in_a);
      write_reg(OUT_ADDR, XBASE + out_a);
      write_reg(START, 2);
      wait_done(polls);
      read_reg(RESULT, result);
      read_reg(CYCLES, cyc);

      bad = 0;
      for (int i = 0; i < N_OUT; i++) begin
        got = int'({xmem[out_a+4*i+3], xmem[out_a+4*i+2], xmem[out_a+4*i+1], xmem[out_a+4*i]});
        if (got !== int'(glog[n*N_OUT + i])) begin
          $display("FAIL  recording %0d logit %0d in XMEM: got %0d, expected %0d", n, i, got, int'(glog[n*N_OUT + i]));
          bad++;
        end
      end
      for (int a = 48; a < 64; a++)
        if (xmem[out_a + a] !== 8'hEE) begin $display("FAIL  recording %0d: wrote past the 48 logit bytes", n); bad++; end
      if (result !== 32'(gpred[n])) begin $display("FAIL  recording %0d RESULT: got %0d, expected %0d", n, result, gpred[n]); bad++; end
      if (cyc !== EXP_CYCLES) begin $display("FAIL  recording %0d CYCLES: got %0d, expected %0d", n, cyc, EXP_CYCLES); bad++; end
      if (bad == 0) $display("ok    recording %0d: RESULT = %0d, 12 logits in XMEM equal Python, CYCLES = %0d", n, result, cyc);
      errors += bad;
    end

    if (errors == 0) $display("PASS: lstm_xlr, weights loaded and %0d recordings bit-exact through XMEM and registers", N_TEST);
    else             $display("FAIL: lstm_xlr, %0d errors", errors);
    $finish;
  end

endmodule
