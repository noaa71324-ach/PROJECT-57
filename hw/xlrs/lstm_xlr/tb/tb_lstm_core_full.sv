// tb_lstm_core_full.sv - lstm_core on 100 real recordings, one after the other without a reset
// Checks all 12 logits, the class and the cycle count of every recording against the Python model,
// and counts how many recordings are recognized correctly (Python: 94 of these 100).
// +FIRST=a +COUNT=b runs only part of the recordings.
`timescale 1ns/1ps

module tb_lstm_core_full;

  localparam int N_IN = 10, N_HID = 64, N_OUT = 12, N_STEPS = 49;
  localparam int ROWS = 370, ACC_W = 25, N_REC = 100;
  localparam int EXP_CYCLES = 1 + 49*441 + 81;   // explained in tb_lstm_core.sv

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
  logic [15:0] xin    [N_REC*N_STEPS*N_IN];
  logic [31:0] glog   [N_REC*N_OUT];
  logic [3:0]  gpred  [N_REC];
  logic [3:0]  glabel [N_REC];

  int errors = 0, correct = 0, golden_correct = 0, bad, edges, rec, nl;
  int first = 0, num = N_REC;

  always @(posedge clk) if (out_valid) begin
    if (nl >= N_OUT || int'(out_data) !== int'(glog[rec*N_OUT + nl])) begin
      $display("FAIL  recording %0d logit %0d: got %0d", rec, nl, out_data);
      bad++;
    end
    nl++;
  end

  initial begin
    void'($value$plusargs("FIRST=%d", first));
    void'($value$plusargs("COUNT=%d", num));
    $readmemh("data/weights.hex", wrows);
    $readmemh("data/golden_input.mem", xin);
    $readmemh("data/golden_logits.mem", glog);
    $readmemh("data/golden_pred.mem", gpred);
    $readmemh("data/golden_label.mem", glabel);

    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    for (int a = 0; a < ROWS; a++) begin
      w_wr_en = 1; w_wr_addr = 9'(a); w_wr_data = wrows[a];
      @(posedge clk); #1;
    end
    w_wr_en = 0;

    for (int n = first; n < first + num; n++) begin
      rec = n; nl = 0; bad = 0;
      for (int a = 0; a < N_STEPS*N_IN; a++) begin
        x_wr_en = 1; x_wr_addr = 9'(a); x_wr_data = xin[n*N_STEPS*N_IN + a][8:0];
        @(posedge clk); #1;
      end
      x_wr_en = 0;
      start = 1; @(posedge clk); #1; start = 0;
      edges = 1;
      while (!done && edges < 30000) begin @(posedge clk); #1; edges++; end

      if (nl != N_OUT)                begin $display("FAIL  recording %0d: %0d logits", n, nl); bad++; end
      if (argmax_idx !== 8'(gpred[n])) begin $display("FAIL  recording %0d: class %0d, expected %0d", n, argmax_idx, gpred[n]); bad++; end
      if (cycles !== EXP_CYCLES)      begin $display("FAIL  recording %0d: %0d cycles, expected %0d", n, cycles, EXP_CYCLES); bad++; end
      if (bad == 0) $display("ok    recording %0d: 12 logits equal, class %0d, label %0d, %0d cycles", n, argmax_idx, glabel[n], cycles);
      errors += bad;
      if (argmax_idx === 8'(glabel[n])) correct++;
      if (gpred[n] == glabel[n]) golden_correct++;
    end

    if (correct != golden_correct) begin $display("FAIL  correct: %0d, Python %0d", correct, golden_correct); errors++; end
    if (errors == 0) $display("PASS: lstm_core_full, %0d recordings equal Python, %0d recognized correctly", num, correct);
    else             $display("FAIL: lstm_core_full, %0d errors", errors);
    $finish;
  end

endmodule
