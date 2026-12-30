// tb_lstm_core.sv - lstm_core on 2 real recordings: EVERY internal value against the Python model
// Sums, f, i, o, g, new c and new h of all 49 steps x 64 units, then logits, class and cycle count.
// Data files in tb/data/ come from kws_bit_accurate.py. Run from the tb folder.
`timescale 1ns/1ps

module tb_lstm_core;

  localparam int N_IN = 10, N_HID = 64, N_OUT = 12, N_STEPS = 49;
  localparam int ROWS = 370, ACC_W = 25;
  localparam int N_REC = 2;
  localparam int N_VAL = N_REC*N_STEPS*N_HID;
  // Start edge + 49 steps x 441 + output layer 81. One step: 4 x 76 rows + 3 (last MAC, load)
  // + 64 (g and c) + 64 (tanh) + 6 (last h through the pipeline) = 441.
  localparam int EXP_CYCLES = 1 + 49*441 + 81;

  logic                    clk = 0, rst_n = 0;
  logic                    w_wr_en = 0;
  logic [8:0]              w_wr_addr = 0;
  logic [N_HID*8-1:0]      w_wr_data = 0;
  logic                    x_wr_en = 0;
  logic [8:0]              x_wr_addr = 0;
  logic signed [8:0]       x_wr_data = 0;
  logic [15:0]             shift_cfg = 16'h8989;         // {g, o, i, f}
  logic                    start = 0;
  logic                    busy, done;
  logic [31:0]             cycles;
  logic                    out_valid;
  logic signed [ACC_W-1:0] out_data;
  logic                    argmax_valid;
  logic [7:0]              argmax_idx;

  lstm_core dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  logic [N_HID*8-1:0] wrows [ROWS];
  logic [15:0] xin   [100*N_STEPS*N_IN];
  logic [31:0] glog  [100*N_OUT];
  logic [3:0]  gpred [100];
  logic [31:0] g_af [N_VAL], g_ai [N_VAL], g_ao [N_VAL], g_ag [N_VAL];
  logic [15:0] g_f  [N_VAL], g_i  [N_VAL], g_o  [N_VAL], g_g  [N_VAL], g_c [N_VAL], g_h [N_VAL];

  int errors = 0;
  // how many values of each kind were seen (also the position in the golden file)
  int n_af = 0, n_ai = 0, n_ao = 0, n_ag = 0, n_f = 0, n_i = 0, n_o = 0, n_g = 0, n_c = 0, n_h = 0, n_l = 0;

  task automatic cmp(input string what, input int pos, input int got, input int expected);
    if (got !== expected) begin
      errors++;
      if (errors <= 20)
        $display("FAIL  %s: recording %0d step %0d unit %0d: got %0d, expected %0d", what,
                 pos/(N_STEPS*N_HID), (pos/N_HID) % N_STEPS, pos % N_HID, got, expected);
    end
  endtask

  // Watch the values inside the core
  always @(posedge clk) if (rst_n) begin
    if (dut.chain_on) begin
      case (dut.chain_sum)
        3'd0: begin cmp("sum f", n_af, int'(dut.sr0), g_af[n_af]); n_af++; end
        3'd1: begin cmp("sum i", n_ai, int'(dut.sr0), g_ai[n_ai]); n_ai++; end
        3'd2: begin cmp("sum o", n_ao, int'(dut.sr0), g_ao[n_ao]); n_ao++; end
        3'd3: begin cmp("sum g", n_ag, int'(dut.sr0), g_ag[n_ag]); n_ag++; end
        default: ;
      endcase
    end
    if (dut.gate_wr) begin
      case (dut.what_p2)
        3'd0: begin cmp("f", n_f, int'(dut.afb_y), int'($signed(g_f[n_f]))); n_f++; end
        3'd1: begin cmp("i", n_i, int'(dut.afb_y), int'($signed(g_i[n_i]))); n_i++; end
        3'd2: begin cmp("o", n_o, int'(dut.afb_y), int'($signed(g_o[n_o]))); n_o++; end
        3'd3: begin cmp("g", n_g, int'(dut.afb_y), int'($signed(g_g[n_g]))); n_g++; end
        default: ;
      endcase
    end
    if (dut.c_wr_en) begin cmp("c", n_c, int'(dut.c_new), int'($signed(g_c[n_c]))); n_c++; end
    if (dut.h_wr_en) begin cmp("h", n_h, int'(dut.h_new), int'($signed(g_h[n_h]))); n_h++; end
    if (out_valid) begin
      if (int'(out_data) !== int'(glog[n_l])) begin
        $display("FAIL  logit %0d: got %0d, expected %0d", n_l, out_data, int'(glog[n_l])); errors++;
      end
      n_l++;
    end
  end

  task automatic count(input string what, input int got, input int expected);
    if (got != expected) begin $display("FAIL  %s: got %0d, expected %0d", what, got, expected); errors++; end
    else $display("ok    %s: %0d", what, got);
  endtask

  int edges;

  initial begin
    $readmemh("data/weights.hex", wrows);
    $readmemh("data/golden_input.mem", xin);
    $readmemh("data/golden_logits.mem", glog);
    $readmemh("data/golden_pred.mem", gpred);
    $readmemh("data/golden_steps_acc_f.mem", g_af);
    $readmemh("data/golden_steps_acc_i.mem", g_ai);
    $readmemh("data/golden_steps_acc_o.mem", g_ao);
    $readmemh("data/golden_steps_acc_g.mem", g_ag);
    $readmemh("data/golden_steps_f.mem", g_f);
    $readmemh("data/golden_steps_i.mem", g_i);
    $readmemh("data/golden_steps_o.mem", g_o);
    $readmemh("data/golden_steps_g.mem", g_g);
    $readmemh("data/golden_steps_c.mem", g_c);
    $readmemh("data/golden_steps_h.mem", g_h);

    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    count("busy after reset", busy, 0);
    count("done after reset", done, 0);

    for (int a = 0; a < ROWS; a++) begin
      w_wr_en = 1; w_wr_addr = 9'(a); w_wr_data = wrows[a];
      @(posedge clk); #1;
    end
    w_wr_en = 0;

    // Two recordings one after the other, no reset between them: h and c must start from 0 again
    for (int n = 0; n < N_REC; n++) begin
      for (int a = 0; a < N_STEPS*N_IN; a++) begin
        x_wr_en = 1; x_wr_addr = 9'(a); x_wr_data = xin[n*N_STEPS*N_IN + a][8:0];
        @(posedge clk); #1;
      end
      x_wr_en = 0;

      start = 1; @(posedge clk); #1; start = 0;
      edges = 1;
      while (!done && edges < 30000) begin
        start = (edges == 5000);              // a start pulse while busy must change nothing
        @(posedge clk); #1; edges++;
      end
      start = 0;
      count("argmax_valid together with done", argmax_valid, 1);
      count("class", argmax_idx, gpred[n]);
      count("cycles counted by the testbench", edges, EXP_CYCLES);
      count("cycles port", cycles, EXP_CYCLES);
      @(posedge clk); #1;
      count("argmax_valid is one pulse", argmax_valid, 0);
    end

    count("sums of f checked", n_af, N_VAL);
    count("sums of i checked", n_ai, N_VAL);
    count("sums of o checked", n_ao, N_VAL);
    count("sums of g checked", n_ag, N_VAL);
    count("f values checked", n_f, N_VAL);
    count("i values checked", n_i, N_VAL);
    count("o values checked", n_o, N_VAL);
    count("g values checked", n_g, N_VAL);
    count("c values checked", n_c, N_VAL);
    count("h values checked", n_h, N_VAL);
    count("logits checked", n_l, N_REC*N_OUT);

    if (errors == 0) $display("PASS: lstm_core, every internal value of %0d recordings equals Python", N_REC);
    else             $display("FAIL: lstm_core, %0d errors", errors);
    $finish;
  end

endmodule
