#!/bin/bash
# run_all_tests.sh - run every testbench and save the results in test_results.txt
# Usage (from anywhere):  bash $MY_K5_XLRS/lstm_xlr/tb/run_all_tests.sh
# Each new module adds its file to RTL and its test name to TESTS.

cd "$(dirname "$0")" || exit 1
export PATH=/tools/cadence/XCELIUM/23.09.013/tools/bin:$PATH

RTL="../lstm_pkg.sv ../npe.sv ../weight_mem.sv ../vec_mem.sv ../requantize.sv ../sigmoid_core.sv ../afb.sv ../cell_unit.sv ../argmax.sv ../lstm_core.sv"
TESTS="npe weight_mem vec_mem requantize sigmoid_core afb cell_unit argmax lstm_core lstm_core_full lstm_xlr"
# platform files (read-only, from the course) and the wrapper: only for tb_lstm_xlr
XBOX="$K5_XBOX_SRC/xbox_def_pkg.sv $K5_XBOX_SRC/xbox_xlrs/mem/mem_intf_read.sv $K5_XBOX_SRC/xbox_xlrs/mem/mem_intf_write.sv ../lstm_xlr.sv"
OUT=test_results.txt

{
  echo "SYMPA-LSTM testbench results"
  echo "Date:      $(date '+%Y-%m-%d %H:%M')"
  echo "Simulator: $(xrun -version 2>/dev/null | head -1)"
  echo
} > "$OUT"

npass=0
ntotal=0
for t in $TESTS; do
  ntotal=$((ntotal + 1))
  EXTRA=""
  if [ "$t" = "lstm_xlr" ]; then EXTRA="$XBOX"; fi
  xrun -sv -timescale 1ns/1ps $RTL $EXTRA tb_$t.sv -top tb_$t > run_$t.log 2>&1
  if grep -q "^PASS:" run_$t.log; then res=PASS; npass=$((npass + 1)); else res=FAIL; fi
  {
    echo "==== tb_$t: $res ===="
    grep -E "^(ok |FAIL )" run_$t.log                       # every single check
    grep -E "^(PASS|FAIL):" run_$t.log || echo "FAIL: no result line - see run_$t.log"
    echo
  } >> "$OUT"
  echo "tb_$t: $res"
done

echo "SUMMARY: $npass of $ntotal testbenches passed" >> "$OUT"
echo "SUMMARY: $npass of $ntotal testbenches passed  (details in tb/$OUT)"
