// tb_npe.sv - deterministic self-checking test for npe.sv (signed x, separate acc and sr operations)
// Every expected value is computed by hand (see the comment on each line).
`timescale 1ns/1ps

import lstm_pkg::*;

module tb_npe;

  localparam int ACC_W = 25;

  logic                    clk    = 0;
  logic                    rst_n  = 0;
  logic [1:0]              acc_op = ACC_NOP;
  logic [1:0]              sr_op  = SR_HOLD;
  logic signed [8:0]       x      = 0;
  logic [7:0]              w      = 0;
  logic signed [ACC_W-1:0] sr_in  = 0;
  logic signed [ACC_W-1:0] acc;
  logic signed [ACC_W-1:0] sr;

  int errors = 0;

  npe #(.ACC_W(ACC_W)) dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  // One clock cycle with the given operations, then back to NOP / HOLD
  task automatic step(input logic [1:0] a, input logic [1:0] s, input int xi, input int wi);
    acc_op = a; sr_op = s; x = 9'(xi); w = 8'(wi);
    @(posedge clk); #1;
    acc_op = ACC_NOP; sr_op = SR_HOLD;
  endtask

  task automatic check(input string name, input logic signed [ACC_W-1:0] got, input int expected);
    if (got !== ACC_W'(expected)) begin
      $display("FAIL  %-22s got %0d, expected %0d", name, got, expected);
      errors++;
    end
    else $display("ok    %-22s = %0d", name, got);
  endtask

  initial begin
    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    check("reset acc", acc, 0);
    check("reset sr",  sr,  0);

    // Test 1: bias +10, then MACs with all four sign combinations
    step(ACC_BIAS_HI, SR_HOLD, 0, 'h00);
    step(ACC_BIAS_LO, SR_HOLD, 0, 'h0A);
    check("T1 bias", acc, 10);
    step(ACC_MAC, SR_HOLD,    2,    3);      //    10 + 6      =     16
    check("T1 (+x)(+w)", acc, 16);
    step(ACC_MAC, SR_HOLD,  128,   -1);      //    16 - 128    =   -112
    check("T1 (+x)(-w)", acc, -112);
    step(ACC_MAC, SR_HOLD, -128,  127);      //  -112 - 16256  = -16368
    check("T1 (-x)(+w)", acc, -16368);
    step(ACC_MAC, SR_HOLD, -128, -127);      // -16368 + 16256 =   -112
    check("T1 (-x)(-w)", acc, -112);
    step(ACC_MAC, SR_HOLD, -128, -128);      //  -112 + 16384  =  16272  (largest product)
    check("T1 largest product", acc, 16272);
    step(ACC_NOP, SR_HOLD, 99, 99);
    check("T1 nop", acc, 16272);

    // Test 2: the switch between two gates: sr takes the finished sum in the same cycle
    // in which the accumulator starts the next bias, and shifts while MACs run
    step(ACC_BIAS_HI, SR_LOAD, 0, 'hFE);     // sr <= 16272, bias high byte of -300 (0xFED4)
    check("T2 sr = old sum", sr, 16272);
    check("T2 acc kept", acc, 16272);
    sr_in = -12345;
    step(ACC_BIAS_LO, SR_SHIFT, 0, 'hD4);    // acc <= -300, sr <= neighbour
    check("T2 new bias", acc, -300);
    check("T2 shift", sr, -12345);
    sr_in = 777;
    step(ACC_MAC, SR_SHIFT, -5, 7);          // -300 - 35 = -335
    check("T2 mac + shift: acc", acc, -335);
    check("T2 mac + shift: sr", sr, 777);
    step(ACC_MAC, SR_LOAD, 1, 1);            // sr takes acc from BEFORE this edge
    check("T2 mac + load: acc", acc, -334);
    check("T2 mac + load: sr", sr, -335);

    // Test 3: worst case for the 74 inputs of a gate
    step(ACC_BIAS_HI, SR_HOLD, 0, 'h80);
    step(ACC_BIAS_LO, SR_HOLD, 0, 'h00);     // -32768
    repeat (74) step(ACC_MAC, SR_HOLD, 128, -128);
    check("T3 most negative", acc, -1245184);   // -32768 - 74*16384
    step(ACC_BIAS_HI, SR_HOLD, 0, 'h7F);
    step(ACC_BIAS_LO, SR_HOLD, 0, 'hFF);     // +32767
    repeat (74) step(ACC_MAC, SR_HOLD, -128, -128);
    check("T3 most positive", acc, 1245183);    // 32767 + 74*16384

    if (errors == 0) $display("\nPASS: npe - all checks passed\n");
    else             $display("\nFAIL: npe - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
