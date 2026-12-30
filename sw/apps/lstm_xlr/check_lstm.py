# check_lstm.py - compares the logits that lstm_xlr.c wrote to XMEM (dumped to lstm_test_out.txt)
# with the Python logits. Same check for XON (12 recordings) and XOFF (1 recording).
# Run from the run space ($MY_K5_PROJ/sim/t0) after the run.

import os
SRC = os.path.dirname(os.path.abspath(__file__))
N_OUT, OUT_STRIDE = 12, 64    # must match lstm_xlr.c
WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "(silence)", "(other word)"]

def mem(name):
    return [int(l, 16) for l in open(os.path.join(SRC, name)) if l.strip()]

# every 2-digit hex token of the dump, '#' comments removed
data = []
for line in open("lstm_test_out.txt"):
    for t in line.split("#")[0].split():
        if len(t) == 2:
            data.append(int(t, 16))
n_rec = len(data) // OUT_STRIDE
if n_rec == 0 or len(data) % OUT_STRIDE != 0:
    print("check_lstm.py: FAIL - lstm_test_out.txt has %d bytes, expected a multiple of %d" % (len(data), OUT_STRIDE))
    raise SystemExit

logits = [v - (1 << 32) if v >= (1 << 31) else v for v in mem("golden_logits.mem")]
label = mem("golden_label.mem")
pick = [label.index(k) for k in range(12)]     # the same recordings as gen_lstm_data.py
errors = 0
for n in range(n_rec):
    b = data[n*OUT_STRIDE:n*OUT_STRIDE + 4*N_OUT]
    got = [int.from_bytes(bytes(b[4*k:4*k+4]), "little", signed=True) for k in range(N_OUT)]
    exp = logits[pick[n]*N_OUT:(pick[n]+1)*N_OUT]
    cls = got.index(max(got))                    # lowest index on ties
    if got == exp:
        print("ok    recording %d: heard '%s', said '%s', 12 logits equal Python" % (n, WORDS[cls], WORDS[label[pick[n]]]))
    else:
        errors += 1
        print("FAIL  recording %d: got %s, expected %s" % (n, got, exp))
print("check_lstm.py: %s - %d of %d recordings bit-exact with Python" % ("PASS" if errors == 0 else "FAIL", n_rec - errors, n_rec))
