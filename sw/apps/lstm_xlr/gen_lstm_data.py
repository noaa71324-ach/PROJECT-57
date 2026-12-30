# gen_lstm_data.py - converts the frozen Python export (weights.hex, golden_input.mem) into the hex files
# that lstm_xlr.c loads into XMEM (bytes separated by spaces, 32 per line, '#' lines are comments).
# Run from the run space ($MY_K5_PROJ/sim/t0) before the run; the source files are next to this script.

import os
SRC = os.path.dirname(os.path.abspath(__file__))

N_REC, N_VAL, IN_STRIDE = 12, 490, 1024    # must match lstm_xlr.c (N_REC with XON; XOFF uses only the first)

def write_bytes(name, title, data):
    with open(name, "w") as f:
        f.write("# %s (unsigned hex bytes)\n\n" % title)
        for i in range(0, len(data), 32):
            f.write(" ".join("%02x" % b for b in data[i:i+32]) + "\n")

# weights.hex: one row per line, 64 bytes, lane 63 first -> XMEM row = lane 0 first
rows = [l.strip() for l in open(os.path.join(SRC, "weights.hex")) if l.strip()]
assert len(rows) == 370 and all(len(r) == 128 for r in rows), "weights.hex must have 370 rows of 64 bytes"
w = []
for r in rows:
    w += [int(r[2*(63-j):2*(63-j)+2], 16) for j in range(64)]
write_bytes("lstm_weights_in.txt", "Weight rows, 370 x 64 bytes, byte j = lane j", w)

# golden_input.mem: one int16 per line, 490 per recording -> little endian bytes, padded to 1024
val = [int(l, 16) for l in open(os.path.join(SRC, "golden_input.mem")) if l.strip()]
assert len(val) == 100 * N_VAL, "golden_input.mem must have 100 recordings"
# the first recording of each of the 12 classes, right or wrong
label = [int(l, 16) for l in open(os.path.join(SRC, "golden_label.mem")) if l.strip()]
pick = [label.index(k) for k in range(N_REC)]
x = []
for n in pick:
    for v in val[n*N_VAL:(n+1)*N_VAL]:
        x += [v & 255, v >> 8]
    x += [0] * (IN_STRIDE - 2*N_VAL)
write_bytes("lstm_inputs_in.txt", "%d test recordings, %d bytes apart" % (N_REC, IN_STRIDE), x)

print("gen_lstm_data.py: wrote lstm_weights_in.txt (%d bytes), lstm_inputs_in.txt (%d bytes)" % (len(w), len(x)))
