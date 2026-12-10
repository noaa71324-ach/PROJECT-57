# check_sympa.py - compares the logits that sympa_xlr.c wrote to XMEM (dumped to sympa_test_out.txt)
# with expected.txt from Python (label, class, 10 logits per line). Same check for XON and XOFF.

import os
SRC = os.path.dirname(os.path.abspath(__file__))   # weights.hex, test_images.hex, expected.txt are here

N_IMG, N_OUT, OUT_STRIDE = 5, 10, 64    # must match sympa_xlr.c

# every 2-digit hex token of the dump, '#' comments removed
data = []
for line in open("sympa_test_out.txt"):
    for t in line.split("#")[0].split():
        if len(t) == 2:
            data.append(int(t, 16))
if len(data) != N_IMG * OUT_STRIDE:
    print("check_sympa.py: FAIL - expected %d bytes in sympa_test_out.txt, found %d" % (N_IMG * OUT_STRIDE, len(data)))
    raise SystemExit

exp = [list(map(int, l.split())) for l in open(os.path.join(SRC, "expected.txt")) if l.strip()]
errors = 0
for i in range(N_IMG):
    b = data[i*OUT_STRIDE:i*OUT_STRIDE + 4*N_OUT]
    got = [int.from_bytes(bytes(b[4*o:4*o+4]), "little", signed=True) for o in range(N_OUT)]
    cls = got.index(max(got))                    # lowest index on ties
    label, exp_cls, exp_logits = exp[i][0], exp[i][1], exp[i][2:]
    if got == exp_logits and cls == exp_cls:
        print("ok    image %d: class %d (label %d), 10 logits equal Python" % (i, cls, label))
    else:
        errors += 1
        print("FAIL  image %d: got %s class %d, expected %s class %d" % (i, got, cls, exp_logits, exp_cls))
print("check_sympa.py: %s - %d of %d images bit-exact with Python" % ("PASS" if errors == 0 else "FAIL", N_IMG - errors, N_IMG))
