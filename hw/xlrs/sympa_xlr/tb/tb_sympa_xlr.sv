// tb_sympa_xlr.sv - the K5-XBOX wrapper with a model of the platform: XMEM, mem_intf and host registers
// Does what the C program will do:
//   1. put the 852 weight rows in XMEM (byte i of a row = lane i), START = 1, wait for DONE
//   2. for the first N_TEST images: put the 784 input bytes in XMEM, START = 2, wait for DONE,
//      check RESULT, CYCLES and the 10 logits the wrapper wrote to XMEM (int32, little endian)
// Uses the same files as tb_sympa_core_fmnist (weights.hex, test_images.hex, expected.txt).
`timescale 1ns/1ps

import xbox_def_pkg::*;

module tb_sympa_xlr;

  localparam int N_IN    = 784;
  localparam int N_OUT   = 10;
  localparam int ROWS    = 852;
  localparam int N_TEST  = 5;
  localparam int MEM_LAT = 3;                 // cycles from mem_req to mem_valid / mem_ack (a guess)

  // XMEM layout (offsets from 0x40000000; all on 32-byte lines)
  localparam int W_OFS   = 16'h0000;          // 852 x 64 = 54,528 bytes
  localparam int IMG_OFS = 16'hD800;          // 784 bytes
  localparam int OUT_OFS = 16'hDC00;          // 40 bytes
  localparam int XBASE   = 32'h4000_0000;

  // register indexes (same as sympa_xlr.sv)
  localparam int IMG_ADDR = 0, W_ADDR = 1, W_ROW0 = 2, W_NROWS = 3, OUT_ADDR = 4,
                 START = 5, DONE = 6, RESULT = 7, CYCLES = 8;

  logic clk   = 0;
  logic rst_n = 0;

  logic [XBOX_NUM_REGS-1:0][31:0] host_regs             = '0;
  logic [XBOX_NUM_REGS-1:0]       host_regs_valid_pulse = '0;
  logic [XBOX_NUM_REGS-1:0][31:0] host_regs_data_out;
  logic [XBOX_NUM_REGS-1:0]       host_regs_valid_out;
  logic [XBOX_NUM_REGS-1:0]       host_regs_read_pulse  = '0;

  mem_intf_read  mem_rd ();
  mem_intf_write mem_wr ();

  sympa_xlr dut (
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

  // Poll DONE like the C program (while (!*DONE_REG)); returns the number of polls
  task automatic wait_done(output int polls);
    logic [31:0] v;
    polls = 0;
    do begin
      read_reg(DONE, v);
      polls++;
      if (polls > 100000) begin $display("FAIL  timeout waiting for DONE"); $finish; end
    end while (v[0] == 1'b0);
  endtask

  // ---------------------------------------------------------------------------
  // Test
  // ---------------------------------------------------------------------------
  logic [511:0] wrows  [ROWS];
  logic [7:0]   images [100*N_IN];
  int errors = 0;
  int fd, label, cls, exp_logit [N_OUT];

  initial begin
    logic [31:0] v, result, cyc;
    int polls, bad;

    $readmemh("weights.hex", wrows);
    $readmemh("test_images.hex", images);
    fd = $fopen("expected.txt", "r");
    if (fd == 0) begin $display("FAIL: cannot open expected.txt"); $finish; end
    foreach (xmem[a]) xmem[a] = 8'h00;

    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    repeat (2) @(posedge clk); #1;

    // 1. weights into XMEM (row r at W_OFS + 64r, byte j = lane j), then START = 1
    for (int r = 0; r < ROWS; r++)
      for (int j = 0; j < 64; j++) xmem[W_OFS + 64*r + j] = wrows[r][8*j +: 8];

    write_reg(W_ADDR,  XBASE + W_OFS);
    write_reg(W_ROW0,  0);
    write_reg(W_NROWS, ROWS);
    write_reg(START,   1);
    wait_done(polls);
    $display("ok    weight load: DONE after %0d polls", polls);
    read_reg(DONE, v);
    if (v[0] !== 1'b0) begin $display("FAIL  DONE still 1 after it was read"); errors++; end
    else $display("ok    DONE cleared after it was read");

    // 2. images
    write_reg(IMG_ADDR, XBASE + IMG_OFS);
    write_reg(OUT_ADDR, XBASE + OUT_OFS);
    for (int img = 0; img < N_TEST; img++) begin
      void'($fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d", label, cls,
                    exp_logit[0], exp_logit[1], exp_logit[2], exp_logit[3], exp_logit[4],
                    exp_logit[5], exp_logit[6], exp_logit[7], exp_logit[8], exp_logit[9]));
      for (int k = 0; k < N_IN; k++) xmem[IMG_OFS + k] = images[img*N_IN + k];
      for (int a = 0; a < 64; a++)   xmem[OUT_OFS + a] = 8'hEE;   // so a missing write shows up

      write_reg(START, 2);
      wait_done(polls);
      read_reg(RESULT, result);
      read_reg(CYCLES, cyc);

      bad = 0;
      for (int i = 0; i < N_OUT; i++) begin
        int got;
        got = int'({xmem[OUT_OFS+4*i+3], xmem[OUT_OFS+4*i+2], xmem[OUT_OFS+4*i+1], xmem[OUT_OFS+4*i]});
        if (got != exp_logit[i]) begin
          $display("FAIL  image %0d logit %0d in XMEM: got %0d, expected %0d", img, i, got, exp_logit[i]);
          bad++;
        end
      end
      if (xmem[OUT_OFS+40] !== 8'hEE) begin $display("FAIL  image %0d: wrote past the 40 logit bytes", img); bad++; end
      if (result != cls)  begin $display("FAIL  image %0d RESULT: got %0d, expected %0d", img, result, cls); bad++; end
      // CYCLES counts from core start to done, so it includes the waits for XMEM reads: 870 + read stalls
      if (cyc < 870 || cyc > 2000) begin $display("FAIL  image %0d CYCLES: got %0d, expected 870 .. 2000", img, cyc); bad++; end
      if (bad == 0) $display("ok    image %0d: RESULT = %0d (label %0d), 10 logits in XMEM equal Python, CYCLES = %0d (870 + XMEM read waits)",
                             img, result, label, cyc);
      errors += bad;
    end
    $fclose(fd);

    if (errors == 0) $display("\nPASS: sympa_xlr - weights loaded and %0d images bit-exact through XMEM and registers\n", N_TEST);
    else             $display("\nFAIL: sympa_xlr - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
