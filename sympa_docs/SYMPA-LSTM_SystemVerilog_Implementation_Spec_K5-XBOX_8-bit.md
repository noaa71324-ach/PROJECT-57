# SYMPA-LSTM: SystemVerilog Implementation Spec (K5-XBOX, 8-bit)

Dec 30, 2026

## 1. Purpose and scope

Build `lstm_xlr`, a K5-XBOX accelerator that recognises one spoken word out of 12 classes in about 0.44 ms at 50 MHz. The network is an LSTM with 64 units followed by a linear layer. It reuses the SYMPA array (64 NPEs, one weight row per cycle, SR chain) and the single `sigmoid_57` activation block of the finished MLP design.

- **In scope:** the LSTM core, the wrapper, the C driver and C reference model, simulation, synthesis for the DE10-Lite.
- **Out of scope:** computing the MFCC features (done in Python; may move to C on the K5 CPU later, with no change to the accelerator), live microphone input, training in hardware.
- **Classes, index 0 to 11:** yes, no, up, down, left, right, on, off, stop, go, silence, unknown.
- **Accuracy reference:** 92.37% on 4,888 test recordings, 8-bit integers with our sigmoid (students’ Colab run).

The MLP design in `sympa_xlr/` stays unchanged. The new design lives in its own folder, `lstm_xlr/`.

## 2. What is reused and what is new

| Module | Status | Change from the MLP design |
| --- | --- | --- |
| `sigmoid_core` | Reused as is | None |
| `argmax` | Reused as is | Parameter N\_OUT = 12 |
| `weight_mem` | Reused as is | Parameter DEPTH = 512 |
| `npe` | Small change | Input x is 9-bit signed; the accumulator and the SR get separate operation codes |
| `requantize` | Small change | The shift is an input (7, 8 or 9), not a parameter |
| `afb` | Small change | Shift input, and a tanh mode that outputs 2y − 128 |
| `vec_mem` | New | Small memory for one vector: x, h, c, f, i, o |
| `cell_unit` | New | Element-wise update of c and h |
| `lstm_core` | New | Controller for 49 steps, 4 gates and the output layer |
| `lstm_xlr` | Adapted | Loads 490 values instead of 784, writes 12 logits, one extra register |

## 3. Arithmetic

Every operation below is an integer operation, and `kws_bit_accurate.py` computes exactly the same integers. The RTL and the C model must match it bit for bit.

| Signal | Format | Range | Bits |
| --- | --- | --- | --- |
| x (MFCC input), h (output) | signed Q1.7 | −128 to 128 | 9 |
| Weights | signed, F fraction bits | −127 to 127 | 8 |
| Bias | signed, 7 + F fraction bits | 16-bit signed | 16 |
| Accumulator | signed, 7 + F fraction bits | worst case ±245,109 | 25 |
| Gates f, i, o | unsigned Q1.7 | 0 to 128 | 8 |
| g and tanh(c) | signed Q1.7 | −128 to 128 | 9 |
| Cell state c | signed Q3.12 | −32,767 to 32,767 | 16 |

F per gate comes from the trained weights: f = 6, i = 5, o = 6, g = 6, output = 6. The largest bias is 11,489.

**One time step.** v = \[x, h\] has 74 values: x first (10), then the previous h (64). S(a, s) means: round and shift a right by s, clamp to ±127, then `sigmoid_core`.

1. acc\_k = W\_k · v + b\_k, for k = f, i, o, g
2. f = S(acc\_f, 9), i = S(acc\_i, 8), o = S(acc\_o, 9)
3. g = 2·S(acc\_g, 8) − 128. This is tanh, because tanh(y) = 2·sigmoid(2y) − 1, and one shift less doubles the input.
4. c\_new = clamp(((f·c + 64) >> 7) + ((i·g + 2) >> 2), ±32,767)
5. h\_new = (o · (2·S(c\_new, 7) − 128) + 64) >> 7

At step 0, h and c are 0. After 49 steps: logits = W\_out · h + b\_out, with no activation, and the answer is the index of the largest logit (lowest index on ties).

All shifts are arithmetic. The shift of a gate is F + 3, and F + 2 for g.

## 4. Weight memory layout

The weight memory has 370 used rows of 64 bytes (23,680 bytes). Lane j of every row belongs to NPE j. The file is `weights.hex`.

| Rows | Content |
| --- | --- |
| 0–75 | Gate f: bias high bytes, bias low bytes, then 74 weight rows (10 for x, 64 for h) |
| 76–151 | Gate i, same order |
| 152–227 | Gate o, same order |
| 228–303 | Gate g, same order |
| 304–305 | Output bias, high then low bytes (lanes 0 to 11) |
| 306–369 | Output weights, row 306 + j = h\_j (lanes 0 to 11; the other lanes hold 0) |

## 5. Modules

```text
lstm_xlr            K5-XBOX wrapper: registers, XMEM reads and writes
  lstm_core         controller, 49 steps
    weight_mem      512 rows x 64 bytes
    npe x 64        MAC + SR chain
    vec_mem         x (490 x 9), h, c, f, i, o (64 values each)
    afb             requantize + sigmoid_core + tanh mode
    cell_unit       c and h update
    argmax          12 logits
```

**5.1 npe.** Two independent operation codes, so the SR chain can shift gate k out while the accumulators already work on gate k+1:

- `acc_op`: NOP, BIAS\_HI, BIAS\_LO (acc = 16-bit bias), MAC (acc = acc + x·w)
- `sr_op`: HOLD, LOAD (sr = acc), SHIFT (sr = sr of the next NPE)

**5.2 afb.** Inputs: the sum, the shift and `tanh_mode`. Output two cycles later, with a register between requantize and the sigmoid (it raised Fmax from 44 to 69 MHz): y (0 to 128), or 2y − 128 in tanh mode, as a 9-bit signed value. There is ONE activation block for everything, as in Medus et al.

**5.3 vec\_mem.** Simple dual-port memory (one write, one read port), read latency 2 cycles, the same as `weight_mem`. A memory cannot be reset, so at step 0 the core uses 0 in place of what it reads from h and c.

**5.4 cell\_unit.** Two operations, one element per cycle:

- **C update:** takes f\_j, c\_j, i\_j, g\_j and returns c\_new\_j. Needs a 9×16 and a 9×9 multiplier.
- **H update:** takes o\_j and tanh(c\_new\_j) and returns h\_new\_j. It shares the 9×9 multiplier with i·g, because the two operations never run in the same cycle.

Registers follow the multipliers and the clamp, to keep the 50 MHz timing.

## 6. Schedule

One step takes 441 cycles, and a whole recording 21,691 cycles (0.43 ms at 50 MHz), without the XMEM transfers. Confirmed in simulation: 1 + 49 × 441 + 81.

| Phase of one step | Cycles | What happens |
| --- | --- | --- |
| Gates f, i, o, g | 4 × 76 | 2 bias rows and 74 MAC rows per gate. While gate k+1 computes, the 64 sums of gate k shift through the AFB into the f, i or o memory |
| Shift g | 67 | The sums of g leave the SR chain; each g\_j goes straight to `cell_unit`, which writes c\_new\_j |
| Compute h | 70 | c\_new\_j goes through the AFB in tanh mode; `cell_unit` writes h\_new\_j |

A shift takes 64 cycles and a gate takes 76, so the SR chain is always free in time. h is written only after all four gates have read the old h, so one h memory is enough.

After step 48: the output layer takes 66 rows, then 12 logits shift out to `argmax`, 81 cycles in all.

## 7. Wrapper, registers and XMEM

The port list, the START and DONE handling and the memory handshake are the same as in `sympa_xlr`.

| Index | Name | Dir | Meaning |
| --- | --- | --- | --- |
| 0 | IN\_ADDR | W | XMEM address of the 490 input values |
| 1 | W\_ADDR | W | XMEM address of the weight rows |
| 2 | W\_ROW0 | W | First weight row to write |
| 3 | W\_NROWS | W | Number of rows to load |
| 4 | OUT\_ADDR | W | XMEM address for the 12 logits (48 bytes) |
| 5 | START | W | 1 = load weights, 2 = run one recording |
| 6 | DONE | R | Bit 0 = finished, cleared on read |
| 7 | RESULT | R | Class 0 to 11 |
| 8 | CYCLES | R | Core cycles of the last recording |
| 9 | SHIFT\_CFG | W | Requantize shifts, 4 bits each: f \[3:0\], i \[7:4\], o \[11:8\], g \[15:12\]. The value for our weights is 0x8989 |

SHIFT\_CFG lets us load retrained weights with other F values without a new synthesis.

| XMEM offset | Content |
| --- | --- |
| 0x0000 | Weights, 370 × 64 bytes |
| 0x6000 | Up to 36 recordings, 1,024 bytes apart. One recording = 490 values, 16-bit little endian, step by step |
| 0xF000 | Results, 64 bytes apart: 12 logits, 32-bit little endian |

Inputs use 16 bits because the value +128 does not fit in a signed byte. All weights fit in XMEM at once.

## 8. Software

- **Driver:** load the weights once, write SHIFT\_CFG, then START = 2 for each recording.
- **C reference model:** the same integers as section 3, about 929,000 multiplications per recording. It runs on the K5 CPU without the accelerator.
- **Speedup:** K5 cycles of the C model divided by 8 (8 hardware threads), against the accelerator, for the network only. MFCC time is not included, and the report must say so.

## 9. Verification

Each block gets its own testbench, checked against the Python golden files before the next block starts.

| Order | Test | Golden data |
| --- | --- | --- |
| 1 | `npe`: signed x, load and shift during a MAC | Computed in the testbench |
| 2 | `requantize`, `afb`: all shifts, both modes | Computed in the testbench |
| 3 | `cell_unit`: rounding, saturation of c, random values | `Computed in the testbench` |
| 4 | `vec_mem`, `argmax` with 12 classes | Computed in the testbench |
| 5 | `lstm_core`: one recording, every f, i, o, g, c, h of all 49 steps | `golden_steps_*.mem` |
| 6 | `lstm_core`: 100 recordings, all logits and classes | `golden_logits.mem`, `golden_pred.mem` |
| 7 | `lstm_xlr`: weight load and four recordings through XMEM | `golden_logits.mem` |
| 8 | `launch_k5_sim`, with and without the accelerator | Python logits |

All PASS lines are saved to `tb/test_results.txt` by `run_all_tests.sh`.

## 10. Acceptance criteria

1. 100 of 100 golden recordings are bit-exact in the 12 logits and the class.
2. Core cycles per recording: at most 24,000.
3. `qsyn_xlr lstm_xlr -all`: at most 20,000 LEs and Fmax of at least 50 MHz. Expected: about 7,000 to 9,000 LEs, 67 of 288 embedded 9-bit multipliers.
4. The weight memory maps to M9K.
5. The C model and the accelerator write identical logits in `launch_k5_sim`.

## 11. Choices to review

- [ ] The new folder and module are called `lstm_xlr`.
- [ ] The shifts are set by a register (SHIFT\_CFG), not fixed in the RTL.
- [ ] The whole recording is loaded into the core before it starts. This costs about 600 cycles and keeps the controller simple.
- [ ] h is computed in a separate pass after c. This costs about 67 cycles per step and keeps a single sigmoid block, which is the idea of SYMPA.

## 12. Measured results

The accelerator runs one recording in 22,355 K5 cycles, 381 times fewer than the C model on the K5 CPU, with identical results. Measured on 2026-12-29.

| Measurement | Result | Target |
| --- | --- | --- |
| Testbenches in Xcelium | 11 of 11 pass | all |
| Golden recordings, RTL against Python | 100 of 100 bit-exact, 94 recognised correctly | 100 of 100 |
| `lstm_core` cycles per recording | 21,691 | at most 24,000 |
| Logic elements | 6,138 of 49,760 (12%) after the fitter | at most 20,000 |
| Fmax | 68.99 MHz | at least 50 MHz |
| Memory bits and multipliers | 269,690 of 1,677,312 (16%); 67 of 288 embedded 9-bit multipliers (23%) | fits the DE10-Lite |
| `launch_k5_sim` with the accelerator | 12 of 12 recordings bit-exact | all |
| `launch_k5_sim` without the accelerator | 1 of 1 recording bit-exact | all |
| Weight load, once | 2,011 K5 cycles |  |
| One recording, accelerator, XMEM transfers included | 22,355 K5 cycles |  |
| One recording, C model, divided by 8 threads | 8,527,896 K5 cycles |  |
| Speedup, network only | 381× |  |

The MFCC features are computed in advance in Python, so their time is in neither number of the speedup.
