// tb_sympa_core_fmnist.sv - sympa_core with the REAL trained weights on real Fashion-MNIST test images
// The three input files come from export_for_hw() in quant_vs_ideal.py (run once, then frozen):
//   weights.hex      852 rows x 64 bytes, lane 63 first (spec section 6.1)
//   test_images.hex  N_IMG x 784 input bytes (0..128), one per line
//   expected.txt     per image: label, class, logit 0 .. logit 9 (from the Python integer model)
// Pass: for every image all 10 logits and the class equal Python bit for bit, in 870 cycles.
`timescale 1ns/1ps

module tb_sympa_core_fmnist;

  localparam int N_IN  = 784;
  localparam int N_HID = 64;
  localparam int N_OUT = 10;
  localparam int DEPTH = 1024;
  localparam int ACC_W = 25;
  localparam int AW    = 10;
  localparam int ROWS  = 852;
  localparam int N_IMG = 100;

  logic                    clk      = 0;
  logic                    rst_n    = 0;
  logic                    wr_en    = 0;
  logic [AW-1:0]           wr_addr  = 0;
  logic [N_HID*8-1:0]      wr_data  = 0;
  logic                    start    = 0;
  logic                    busy, done;
  logic [31:0]             cycles;
  logic                    in_valid = 0;
  logic                    in_ready;
  logic [7:0]              in_data  = 0;
  logic                    out_valid;
  logic signed [ACC_W-1:0] out_data;
  logic                    argmax_valid;
  logic [7:0]              argmax_idx;

  logic [N_HID*8-1:0] wrows  [ROWS];
  logic [7:0]         images [N_IMG*N_IN];

  int errors = 0;

  sympa_core #(.N_IN(N_IN), .N_HID(N_HID), .N_OUT(N_OUT), .DEPTH(DEPTH), .ACC_W(ACC_W), .SHIFT(9)) dut (.*);

  always #10 clk = ~clk;   // 50 MHz

  int got [$];
  always @(posedge clk) if (out_valid) got.push_back($signed(out_data));

  int fd, label, cls, exp_logit [N_OUT];
  int n_ok_img = 0, n_correct_label = 0;

  initial begin
    $readmemh("weights.hex", wrows);
    $readmemh("test_images.hex", images);
    fd = $fopen("expected.txt", "r");
    if (fd == 0) begin $display("FAIL: cannot open expected.txt"); $finish; end

    repeat (2) @(posedge clk); #1;
    rst_n = 1;

    // Load the 852 weight rows through the write port, as the wrapper will
    for (int r = 0; r < ROWS; r++) begin
      wr_en = 1; wr_addr = AW'(r); wr_data = wrows[r];
      @(posedge clk); #1;
    end
    wr_en = 0;

    for (int img = 0; img < N_IMG; img++) begin
      int bad;
      void'($fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d", label, cls,
                    exp_logit[0], exp_logit[1], exp_logit[2], exp_logit[3], exp_logit[4],
                    exp_logit[5], exp_logit[6], exp_logit[7], exp_logit[8], exp_logit[9]));

      // one inference
      got.delete();
      start = 1;
      @(posedge clk); #1;
      start = 0;
      for (int k = 0; k < N_IN; k++) begin
        in_valid = 1;
        in_data  = images[img*N_IN + k];
        while (!in_ready) begin @(posedge clk); #1; end
        @(posedge clk); #1;
      end
      in_valid = 0;
      while (!done) begin @(posedge clk); #1; end

      // compare with Python
      bad = 0;
      if (got.size() != N_OUT) bad++;
      else for (int i = 0; i < N_OUT; i++) if (got[i] != exp_logit[i]) bad++;
      if (argmax_idx !== 8'(cls)) bad++;
      if (cycles != 32'd870) bad++;

      if (bad == 0) begin
        n_ok_img++;
        $display("ok    image %3d: class %0d (label %0d), 10 logits equal Python, %0d cycles", img, argmax_idx, label, cycles);
      end
      else begin
        $display("FAIL  image %3d: class %0d expected %0d, cycles %0d", img, argmax_idx, cls, cycles);
        for (int i = 0; i < N_OUT && i < got.size(); i++)
          if (got[i] != exp_logit[i]) $display("        logit %0d: got %0d, expected %0d", i, got[i], exp_logit[i]);
        errors++;
      end
      if (argmax_idx == 8'(label)) n_correct_label++;
    end
    $fclose(fd);

    $display("%s  summary: %0d of %0d images bit-exact with Python; hardware class = true label for %0d of %0d",
             (errors == 0) ? "ok  " : "FAIL", n_ok_img, N_IMG, n_correct_label, N_IMG);
    if (errors == 0) $display("\nPASS: sympa_core on %0d Fashion-MNIST images - all bit-exact\n", N_IMG);
    else             $display("\nFAIL: sympa_core Fashion-MNIST - %0d image(s) differ\n", errors);
    $finish;
  end

endmodule
