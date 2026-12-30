// tb_argmax.sv - self-checking test for argmax.sv with the 12 classes of keyword spotting
`timescale 1ns/1ps

module tb_argmax;

  localparam int ACC_W = 25;
  localparam int N_OUT = 12;

  logic                    clk      = 0;
  logic                    rst_n    = 0;
  logic                    in_valid = 0;
  logic signed [ACC_W-1:0] in_data  = '0;
  logic                    out_valid;
  logic [7:0]              out_idx;
  int errors = 0;
  int v [N_OUT];                              // the 12 logits of the current set

  argmax #(.ACC_W(ACC_W), .N_OUT(N_OUT)) dut (.*);

  always #10 clk = ~clk;

  // Send the 12 logits in v (with an idle cycle after each one if gaps is set) and check the answer
  task automatic send_set(input string name, input bit gaps, input int expected);
    logic early;
    early = 0;
    for (int k = 0; k < N_OUT; k++) begin
      in_valid = 1; in_data = ACC_W'(v[k]);
      @(posedge clk); #1;
      in_valid = 0;
      if (k < N_OUT-1) begin
        early |= out_valid;
        if (gaps) begin @(posedge clk); #1; early |= out_valid; end
      end
    end
    if (out_valid !== 1'b1 || early || out_idx !== 8'(expected)) begin
      $display("FAIL  %-24s out_valid=%0b early=%0b idx=%0d, expected %0d", name, out_valid, early, out_idx, expected);
      errors++;
    end
    else $display("ok    %-24s -> class %0d", name, out_idx);
  endtask

  initial begin
    repeat (2) @(posedge clk); #1;
    rst_n = 1;
    v = '{1, 5, -3, 900, 2, 7, 8, 899, 0, 1, 2, 3};
    send_set("largest in the middle", 0, 3);
    v = '{1, 5, -3, 900, 2, 7, 8, 899, 0, 1, 2, 901};
    send_set("largest is class 11", 0, 11);
    v = '{50, 5, -3, 9, 2, 7, 8, 8, 0, 1, 2, 3};
    send_set("largest is class 0", 0, 0);
    v = '{-9, -8, -7, -6, -5, -4, -3, -2, -20, -30, -1, -11};
    send_set("all negative", 0, 10);
    v = '{0, 4, 7, 1, 7, 7, 2, 3, 4, 5, 6, 7};
    send_set("tie: lowest index", 0, 2);
    v = '{-5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5};
    send_set("all equal", 0, 0);
    v = '{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 12};
    send_set("with gaps", 1, 10);

    if (errors == 0) $display("\nPASS: argmax - all checks passed\n");
    else             $display("\nFAIL: argmax - %0d check(s) failed\n", errors);
    $finish;
  end

endmodule
