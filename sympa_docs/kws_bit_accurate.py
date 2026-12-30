# -*- coding: utf-8 -*-
"""
kws_bit_accurate.py - bit-exact integer model of the LSTM 64 keyword-spotting network.

It reads the trained weights (lstm64_8bit.pt from kws_lstm.py), turns them into integers, runs the
network exactly as the hardware will, and writes the files the RTL testbenches and the C code need.

    python kws_bit_accurate.py --weights lstm64_8bit.pt                    weights only
    python kws_bit_accurate.py --weights lstm64_8bit.pt --features         + accuracy on all real test
                                                                           recordings + golden vectors
--features needs the Speech Commands recordings (2.4 GB, downloaded once into ./kws_data).

One time step t (x = 10 inputs, h = 64 previous outputs, v = [x, h] = 74 values, signed Q1.7):
    acc_k = W_k * v + b_k                      k = f, i, o, g       fraction bits 7 + F_k
    f, i, o = S(acc_k)                         Q1.7, 0..128
    g = 2*S(2*acc_g) - 128                     Q1.7, -128..128      (this is tanh)
    c = sat16( (f*c + 64 >> 7) + (i*g + 2 >> 2) )                   Q3.12
    h = (o * (2*S(2*c) - 128) + 64) >> 7       Q1.7
After 49 steps: logits = W_out * h + b_out, answer = index of the largest one (lowest index on ties).

Files written to --out:
    w_f, w_i, w_o, w_g .mem   int8, 2 hex digits, row by row: W[unit][input], 64 x 74 (x first, then h)
    w_out.mem                 int8, 12 x 64
    b_*.mem                   int32, 8 hex digits, in accumulator scale
    weights.hex               the weight memory: 370 rows of 64 bytes, lane 63 first ($readmemh)
                              row 76*k + 0, 1 = bias of gate k (high byte, low byte), k = f, i, o, g
                              row 76*k + 2+m  = weights of input m of v = [x, h]
                              rows 304, 305 = output bias, row 306+j = output weights of h_j
    kws_weights.h             the same numbers for the C reference model
    golden_input.mem          x, 16 bit, [recording][step][10]
    golden_steps_*.mem        every internal value of the first --trace recordings, [recording][step][64]
    golden_logits.mem, golden_pred.mem, golden_label.mem
    config.json               F of every gate, sizes and the largest values seen
"""
import argparse
import json
import os
import numpy as np
import torch
import kws_lstm as K

GATES = ["f", "i", "o", "g"]
STEPS, N_IN, N_CLASS = K.STEPS, K.N_MFCC, K.N_CLASS


def requantize(acc, shift):
    """Round, shift right, saturate to +-127: signed Q3.4 for the sigmoid."""
    return np.clip((acc + (1 << (shift - 1))) >> shift, -127, 127)


def sigmoid_core(z):
    """sigmoid_57 on Q3.4 input, Q1.7 output 0..128."""
    return K.our_sigmoid_8bit(z.astype(np.int64) << 9, 13)


def run(x, q, trace=False):
    """x: ints (N, 49, 10). Returns logits, trace dict, largest absolute values."""
    n, H = len(x), q[0][0].shape[0]
    h = np.zeros((n, H), dtype=np.int64)
    c = np.zeros((n, H), dtype=np.int64)
    tr = {k: [] for k in ["acc_f", "acc_i", "acc_o", "acc_g", "f", "i", "o", "g", "c", "h"]}
    peak = dict(acc=0, c=0, saturated_c=0)
    for t in range(x.shape[1]):
        v = np.concatenate([x[:, t], h], axis=1).astype(np.int64)
        acc = [v @ w.T + b for w, b, _ in q[:4]]
        F = [k[2] for k in q[:4]]
        f, i, o = (sigmoid_core(requantize(acc[k], 7 + F[k] - 4)) for k in range(3))
        g = 2 * sigmoid_core(requantize(acc[3], 7 + F[3] - 5)) - 128      # one shift less = times 2
        c_wide = ((f * c + 64) >> 7) + ((i * g + 2) >> 2)
        c = np.clip(c_wide, -32767, 32767)
        h = (o * (2 * sigmoid_core(requantize(c, 7)) - 128) + 64) >> 7
        peak["acc"] = max(peak["acc"], max(int(np.abs(a).max()) for a in acc))
        peak["c"] = max(peak["c"], int(np.abs(c_wide).max()))
        peak["saturated_c"] += int((c_wide != c).sum())
        if trace:
            for name, val in zip(tr, acc + [f, i, o, g, c, h]):
                tr[name].append(val)
    w, b, _ = q[4]
    logits = h @ w.T + b
    peak["acc"] = max(peak["acc"], int(np.abs(logits).max()))
    return logits, {k: np.stack(a, 1) for k, a in tr.items()} if trace else None, peak


def load_network(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    net = K.KwsLstm(sd["w.0"].shape[0])
    net.load_state_dict(sd)
    net.eval()
    net.quant = True
    return net, K.to_integers(net)


def real_features():
    """The official test recordings, exactly as in kws_lstm.py main()."""
    waves, labels, part, noise_tr, noise_ev = K.load()
    mfcc = K.make_mfcc()
    ts = K.TrainSet(waves, labels, part, noise_tr)
    sample = np.sort(np.random.default_rng(1).permutation(ts.key)[:2000])
    m = mfcc(torch.from_numpy(waves[sample].astype(np.float32) / 32768).to(K.DEV)).reshape(-1, N_IN)
    mean, std = m.mean(0), m.std(0)
    X, Y = K.eval_set(waves, labels, part, noise_ev, 2, mfcc)
    X = torch.round(torch.clamp((X - mean) / (3 * std), -1, 1) * 128)
    return X.long().cpu().numpy(), Y.cpu().numpy(), mean.cpu().numpy(), std.cpu().numpy()


def write_mem(path, values, digits):
    mask = (1 << (4 * digits)) - 1
    with open(path, "w", newline="\n") as f:
        f.writelines(f"{int(v) & mask:0{digits}x}\n" for v in np.asarray(values).reshape(-1))


def bank_rows(q):
    """All weights and biases in weight-memory order: one row per cycle, lane j belongs to NPE j."""
    H, rows = q[0][0].shape[0], []
    for w, b, _ in q:
        assert np.abs(b).max() < 2 ** 15, "bias must fit 16 bits"
        lanes = np.zeros((2 + w.shape[1], H), dtype=np.int64)
        lanes[0, :len(b)] = b >> 8                       # signed high byte
        lanes[1, :len(b)] = b & 255
        lanes[2:, :len(b)] = w.T
        rows.append(lanes)
    return np.concatenate(rows) & 255


def c_array(name, ctype, a):
    return f"static const {ctype} {name}[{a.size}] = {{\n" + ",\n".join(
        "  " + ", ".join(str(int(v)) for v in a.reshape(-1)[s:s + 16]) for s in range(0, a.size, 16)) + "\n};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lstm64_8bit.pt")
    ap.add_argument("--out", default="kws_export")
    ap.add_argument("--features", action="store_true", help="use the real test recordings")
    ap.add_argument("--golden", type=int, default=100, help="recordings in the golden files")
    ap.add_argument("--trace", type=int, default=2, help="recordings with every internal value")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    net, q = load_network(args.weights)
    H = q[0][0].shape[0]
    names = GATES + ["out"]
    print(f"LSTM {H}: F per gate {dict(zip(names, [F for _, _, F in q]))}")
    print(f"weights {sum(w.size for w, _, _ in q):,} bytes, largest bias {max(int(np.abs(b).max()) for _, b, _ in q)}")

    lines = [f"// LSTM {H} keyword spotting, generated by kws_bit_accurate.py", "#include <stdint.h>"]
    for name, (w, b, F) in zip(names, q):
        assert np.abs(w).max() <= 127
        write_mem(f"{args.out}/w_{name}.mem", w, 2)
        write_mem(f"{args.out}/b_{name}.mem", b, 8)
        lines += [f"#define F_{name.upper()} {F}", c_array(f"w_{name}", "int8_t", w), c_array(f"b_{name}", "int32_t", b)]
    with open(f"{args.out}/kws_weights.h", "w", newline="\n") as f:
        f.write("\n".join(lines))
    rows = bank_rows(q)
    with open(f"{args.out}/weights.hex", "w", newline="\n") as f:
        f.writelines("".join(f"{v:02x}" for v in row[::-1]) + "\n" for row in rows)
    print(f"weight memory: {rows.shape[0]} rows x {rows.shape[1]} bytes = {rows.size:,} bytes")
    config = dict(hidden=H, inputs=N_IN, steps=STEPS, classes=N_CLASS, F={n: k[2] for n, k in zip(names, q)})

    if args.features:
        X, Y, mean, std = real_features()
        logits, _, peak = run(X, q)
        other, _ = K.run_int(X, q)
        pred = logits.argmax(1)
        config.update(accuracy=float(100 * np.mean(pred == Y)), test_recordings=len(Y), peak=peak,
                      mfcc_mean=mean.tolist(), mfcc_std=std.tolist())
        print(f"accuracy on {len(Y)} test recordings: {config['accuracy']:.2f}%")
        print(f"same integers as kws_lstm.py: {np.array_equal(logits, other)}   largest values: {peak}")
        pick = np.sort(np.random.default_rng(0).permutation(len(Y))[:args.golden])   # a mix of all classes
        Xg, Yg = X[pick], Y[pick]
        lg, _, _ = run(Xg, q)
        _, tr, _ = run(Xg[:args.trace], q, trace=True)
        write_mem(f"{args.out}/golden_input.mem", Xg, 4)
        write_mem(f"{args.out}/golden_logits.mem", lg, 8)
        write_mem(f"{args.out}/golden_pred.mem", lg.argmax(1), 1)
        write_mem(f"{args.out}/golden_label.mem", Yg, 1)
        for name, val in tr.items():
            write_mem(f"{args.out}/golden_steps_{name}.mem", val, 8 if name.startswith("acc") else 4)
        print(f"golden set: {int((lg.argmax(1) == Yg).sum())} of {len(Yg)} correct")
    with open(f"{args.out}/config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"files written to {args.out}/")


if __name__ == "__main__":
    main()
