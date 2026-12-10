# gen_sympa_data.py - converts the frozen Python export (weights.hex, test_images.hex) into the hex files
# that sympa_xlr.c loads into XMEM (bytes separated by spaces, 32 per line, '#' lines are comments).
# Run from the run space ($MY_K5_PROJ/sim) before the run; the source files are next to this script.

import os
SRC = os.path.dirname(os.path.abspath(__file__))   # weights.hex, test_images.hex, expected.txt are here

N_IMG, N_IN, IMG_STRIDE = 5, 784, 800    # must match sympa_xlr.c

def write_bytes(name, title, data):
    with open(name, "w") as f:
        f.write("# %s (unsigned hex bytes)\n\n" % title)
        for i in range(0, len(data), 32):
            f.write(" ".join("%02x" % b for b in data[i:i+32]) + "\n")

# weights.hex: one row per line, 64 bytes, lane 63 first -> XMEM row = lane 0 first
rows = [l.strip() for l in open(os.path.join(SRC, "weights.hex")) if l.strip()]
assert len(rows) == 852 and all(len(r) == 128 for r in rows), "weights.hex must have 852 rows of 64 bytes"
w = []
for r in rows:
    w += [int(r[2*(63-j):2*(63-j)+2], 16) for j in range(64)]
write_bytes("sympa_weights_in.txt", "Weight rows, 852 x 64 bytes, byte j = lane j", w)

# test_images.hex: one byte per line, 784 per image -> each image padded to 800 bytes
pix = [int(l, 16) for l in open(os.path.join(SRC, "test_images.hex")) if l.strip()]
assert len(pix) >= N_IMG * N_IN, "test_images.hex has fewer than %d images" % N_IMG
img = []
for i in range(N_IMG):
    img += pix[i*N_IN:(i+1)*N_IN] + [0] * (IMG_STRIDE - N_IN)
write_bytes("sympa_images_in.txt", "%d test images, %d bytes apart" % (N_IMG, IMG_STRIDE), img)

print("gen_sympa_data.py: wrote sympa_weights_in.txt (%d bytes), sympa_images_in.txt (%d bytes)" % (len(w), len(img)))
