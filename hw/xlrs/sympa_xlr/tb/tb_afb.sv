// tb_afb.sv - deterministic self-checking test for afb.sv (requantize + sigmoid_core + register)
// Sends sums one per cycle, with a gap, and checks that each activation comes out exactly
// one cycle later: out_valid high and out_data = sigmoid(requantize(sum)).
`timescale 1ns/1ps

module tb_afb;

  localparam int ACC_W = 25;

  logic                    clk      = 0;
  logic                    rst_n    = 0;
  logic                    in_valid = 0;
  logic signed [ACC_W-1:0] in_data  = '0;
  logic                    out_valid;
  logic [7:0]              out_data;
  int errors = 0;

  afb #(.ACC_W(ACC_W), .SHIFT(9)) dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  // Send one sum, wait one clock edge, check the activation
  task automatic send(input string name, input int sum, input int expected);
    in_valid = 1;
    in_data  = ACC_W'(sum);
    @(posedge clk); #1;
    in_valid = 0;
    if (out_valid !== 1'b1 || out_data !== 8'(expected)) begin
      $display("FAIL  %-30s sum=%0d: out_valid=%0b out_data=%0d, expected 1 and %0d",
               name, sum, out_valid, out_data, expected);
      errors++;
    end
    else $display("ok    %-30s sum=%0d -> y = %0d, one cycle later", name, sum, out_data);
  endtask

  // One idle cycle: out_valid must be low after it
  task automatic gap();
    in_valid = 0;
    @(posedge clk); #1;
    if (out_valid !== 1'b0) begin
      $display("FAIL  gap: out_valid is high without input");
      errors++;
    end
    else $display("ok    gap: out_valid stays low");
  endtask

  initial begin
    repeat (2) @(posedge clk); #1;
    if (out_valid !== 1'b0) begin $display("FAIL  reset: out_valid high"); errors++; end
    else $display("ok    reset: out_valid low");
    rst_n = 1;

    //                                 sum          z (requantize)    y (sigmoid)
    send("sum 0",                       0,      64);  // z = 0             -> 0.5
    send("sum 8192 (z = 1.0)",       8192,      93);  // z = 16 = 0x10     -> 0.7266
    send("sum -8192 (z = -1.0)",    -8192,      35);  // -7936>>>9 = -16 = 0x90 -> 128 - 93
    gap();
    send("sum 20480 (z = 2.5)",     20480,     118);  // z = 40 = 0x28     -> 0.9219
    send("largest sum",          16777215,     128);  // z = 0x7F (clamp)  -> 1.0
    send("most negative sum",   -16777216,       0);  // z = 0xFF (clamp)  -> 0.0
    gap();

    if (errors == 0) $display("\nPASS: afb - all checks passed\n");
    else             $display("\nFAIL: afb - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
