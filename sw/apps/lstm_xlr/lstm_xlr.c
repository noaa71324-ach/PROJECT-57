// lstm_xlr.c - keyword spotting with an LSTM (64 units, 12 words) on K5-XBOX,
//              with (XON) or without (XOFF) the lstm_xlr accelerator. Based on sympa_xlr.c.
//
// XMEM layout (all inside the 64 KB XMEM):
//   0x40000000  weights: 370 rows x 64 bytes (row r at +64r, byte j = lane j), spec section 6.1
//   0x40006000  recordings, 1024 bytes apart (490 MFCC values, int16 little endian, 49 steps x 10)
//   0x4000F000  results, 64 bytes apart (12 logits as int32 little endian = 48 bytes)
// The MFCC values are computed in advance in Python; the program and the accelerator run the network.
// Both modes write the logits to XMEM; check_lstm.py compares them with the Python logits.
// Run from $MY_K5_PROJ/sim/t0: python3 gen_lstm_data.py before the run, python3 check_lstm.py after it.

#include <k5_libs.h>

/****************************** MACROS ******************************/

// NOTICE register indexes must match lstm_xlr.sv, this is NOT automated.
#define IN_ADDR_REG_IDX   0
#define W_ADDR_REG_IDX    1
#define W_ROW0_REG_IDX    2
#define W_NROWS_REG_IDX   3
#define OUT_ADDR_REG_IDX  4
#define START_REG_IDX     5
#define DONE_REG_IDX      6
#define RESULT_REG_IDX    7
#define CYCLES_REG_IDX    8
#define SHIFT_CFG_REG_IDX 9

#define XREG(idx) ((volatile unsigned int *) (XBOX_REGS_BASE_ADDR + (4*(idx))))

#define CMD_LOAD_WEIGHTS 1
#define CMD_RUN          2

// Network
#define N_IN     10
#define N_HID    64
#define N_OUT    12
#define N_STEPS  49
#define N_ROWS   370
#define G_ROWS   (2 + N_IN + N_HID)   // rows of one gate: bias high, bias low, x weights, h weights
#define ROW_OUT  (4 * G_ROWS)         // first row of the output layer

// Requantize shifts of our trained weights (config.json: F + 3 for f, i, o and F + 2 for g)
#define SHIFT_F  9
#define SHIFT_I  8
#define SHIFT_O  9
#define SHIFT_G  8
#define SHIFT_C  7                    // tanh(c), fixed in lstm_core.sv

// One recording takes about a million multiply-adds in software, which is slow in simulation.
// Every recording costs the same number of cycles, so one is enough without the accelerator.
#ifdef XON
#define N_REC    12                   // one of each word, at most 36
#else
#define N_REC    1
#endif
#define IN_STRIDE   1024
#define OUT_STRIDE  64

#define XMEM_W_ADDR    ((unsigned char *) 0x40000000)
#define XMEM_IN_ADDR   ((unsigned char *) 0x40006000)
#define XMEM_OUT_ADDR  ((unsigned char *) 0x4000F000)

//---------------------------------------------------------------------------------------------

void load_hex_to_xmem(char *name, int num_bytes, unsigned char *addr) {
  int f = bm_fopen_r(name);
  bm_printf("Loading %s: %d bytes to xmem address 0x%08x\n", name, num_bytes, addr);
  bm_start_soc_load_hex_file(f, num_bytes, addr);
  int num_loaded = 0;
  while (num_loaded == 0) num_loaded = bm_check_soc_load_hex_file();   // num_loaded!=0 indicates completion
  bm_printf("Loaded %d bytes\n", num_loaded);
  bm_fclose(f);
}

void dump_results(void) {
  int f = bm_fopen_w("lstm_test_out.txt");
  bm_start_soc_store_hex_file(f, N_REC * OUT_STRIDE, 32, XMEM_OUT_ADDR);
  int num_dumped = 0;
  while (num_dumped == 0) num_dumped = bm_check_soc_store_hex_file();
  bm_printf("Dumped %d bytes to lstm_test_out.txt\n", num_dumped);
  bm_fclose(f);
}

//---------------------------------------------------------------------------------------------
// Non accelerated reference: the same integer network as the hardware (bit-exact)

// requantize (round, shift, clamp to +-127, Q3.4) and sigmoid_57 (piecewise linear), result Q1.7 (0..128)
static int sigmoid_57(int acc, int shift) {
  static const int intercept[7] = {64, 69, 80, 98, 110, 118, 128};
  int z = (acc + (1 << (shift - 1))) >> shift;
  if (z >  127) z =  127;
  if (z < -127) z = -127;
  int a   = (z < 0) ? -z : z;
  int idx = (a >= 11) + (a >= 24) + (a >= 36) + (a >= 48) + (a >= 64) + (a >= 80);
  int a10 = a << 6;
  int slope;
  switch (idx) {
    case 0:  slope = a10 >> 2;                break;
    case 1:  slope = (a10 >> 3) + (a10 >> 4); break;
    case 2:  slope = a10 >> 3;                break;
    case 3:  slope = a10 >> 4;                break;
    case 4:  slope = a10 >> 5;                break;
    case 5:  slope = a10 >> 6;                break;
    default: slope = 0;                       break;
  }
  int s = (slope + (intercept[idx] << 3)) >> 3;
  return (z < 0) ? 128 - s : s;
}

// acc[j] = bias[j] + sum over the inputs of x*w, for n units. The rows start at row0:
// bias high byte, bias low byte, then one row for each of the nx values of x and the N_HID values of h.
static void linear(int row0, short *x, int nx, int *h, int n, int *acc) {
  unsigned char *hi = XMEM_W_ADDR + 64 * row0;
  unsigned char *lo = hi + 64;
  signed char   *w  = (signed char *) (lo + 64);
  for (int j = 0; j < n; j++) acc[j] = (signed char) hi[j] * 256 + lo[j];
  for (int k = 0; k < nx; k++) {
    int v = x[k];
    for (int j = 0; j < n; j++) acc[j] += v * w[j];
    w += 64;
  }
  for (int k = 0; k < N_HID; k++) {
    int v = h[k];
    for (int j = 0; j < n; j++) acc[j] += v * w[j];
    w += 64;
  }
}

// One recording: x = 490 values, logits written as int32 to out; returns the class (lowest index on ties)
int lstm_nox(short *x, int *out) {
  static int h[N_HID], c[N_HID], acc[N_HID];
  static int f[N_HID], i[N_HID], o[N_HID];

  for (int j = 0; j < N_HID; j++) { h[j] = 0; c[j] = 0; }

  for (int t = 0; t < N_STEPS; t++) {
    linear(0,          x, N_IN, h, N_HID, acc);
    for (int j = 0; j < N_HID; j++) f[j] = sigmoid_57(acc[j], SHIFT_F);
    linear(G_ROWS,     x, N_IN, h, N_HID, acc);
    for (int j = 0; j < N_HID; j++) i[j] = sigmoid_57(acc[j], SHIFT_I);
    linear(2 * G_ROWS, x, N_IN, h, N_HID, acc);
    for (int j = 0; j < N_HID; j++) o[j] = sigmoid_57(acc[j], SHIFT_O);
    linear(3 * G_ROWS, x, N_IN, h, N_HID, acc);

    for (int j = 0; j < N_HID; j++) {
      int g  = 2 * sigmoid_57(acc[j], SHIFT_G) - 128;                      // tanh
      int cn = ((f[j] * c[j] + 64) >> 7) + ((i[j] * g + 2) >> 2);          // Q3.12
      if (cn >  32767) cn =  32767;
      if (cn < -32767) cn = -32767;
      c[j] = cn;
      h[j] = (o[j] * (2 * sigmoid_57(cn, SHIFT_C) - 128) + 64) >> 7;       // Q1.7
    }
    x += N_IN;
  }

  linear(ROW_OUT, x, 0, h, N_OUT, acc);
  int best = 0;
  for (int k = 0; k < N_OUT; k++) {
    out[k] = acc[k];
    if (acc[k] > acc[best]) best = k;
  }
  return best;
}

//---------------------------------------------------------------------------------------------
// Accelerated

void lstm_load_weights_xlr(void) {
  *XREG(W_ADDR_REG_IDX)    = (unsigned int) XMEM_W_ADDR;
  *XREG(W_ROW0_REG_IDX)    = 0;
  *XREG(W_NROWS_REG_IDX)   = N_ROWS;
  *XREG(SHIFT_CFG_REG_IDX) = SHIFT_F | (SHIFT_I << 4) | (SHIFT_O << 8) | (SHIFT_G << 12);
  *XREG(START_REG_IDX)     = CMD_LOAD_WEIGHTS;
  while (!*XREG(DONE_REG_IDX)) { }     // reading DONE = 1 also clears it
}

int lstm_xlr(short *x, int *out) {
  *XREG(IN_ADDR_REG_IDX)  = (unsigned int) x;
  *XREG(OUT_ADDR_REG_IDX) = (unsigned int) out;
  *XREG(START_REG_IDX)    = CMD_RUN;
  while (!*XREG(DONE_REG_IDX)) { }
  return *XREG(RESULT_REG_IDX);
}

//---------------------------------------------------------------------------------------------

int main() {

  static char *words[N_OUT] = {"yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
                               "(silence)", "(other word)"};

  bm_printf("\nSYMPA-LSTM keyword spotting, LSTM 64, 12 words\n");

  boolean is_xlr_enabled = FALSE;
  #ifdef XON
  is_xlr_enabled = TRUE;
  #endif
  if (is_xlr_enabled) bm_printf("\nAccelerator Enabled\n\n");
  else                bm_printf("\nAccelerator Disabled\n\n");

  // Load the XMEM hex files (made before the run by gen_lstm_data.py)
  load_hex_to_xmem("lstm_weights_in.txt", N_ROWS * 64,       XMEM_W_ADDR);
  load_hex_to_xmem("lstm_inputs_in.txt",  N_REC * IN_STRIDE, XMEM_IN_ADDR);

  int start_cycle, end_cycle, cycle_cnt;
  int cls[N_REC];

  // Weight load into the accelerator (done once, so it is timed apart from the recordings)
  if (is_xlr_enabled) {
    ENABLE_CYCLE_COUNT;
    RESET_CYCLE_COUNT;
    GET_CYCLE_COUNT_START(start_cycle);
    lstm_load_weights_xlr();
    GET_CYCLE_COUNT_END(end_cycle);
    bm_printf("\n *** Weight load: %d K5 cycles ***\n", end_cycle - start_cycle);
  }
  else bm_printf("\nRunning the network in software, this takes a while ...\n");

  // Recordings
  ENABLE_CYCLE_COUNT;
  RESET_CYCLE_COUNT;
  GET_CYCLE_COUNT_START(start_cycle);
  for (int n = 0; n < N_REC; n++) {
    short *x   = (short *) (XMEM_IN_ADDR + IN_STRIDE * n);
    int   *out = (int *)   (XMEM_OUT_ADDR + OUT_STRIDE * n);
    if (is_xlr_enabled) cls[n] = lstm_xlr(x, out);
    else                cls[n] = lstm_nox(x, out);
  }
  GET_CYCLE_COUNT_END(end_cycle);
  cycle_cnt = end_cycle - start_cycle;

  #ifndef XON
  cycle_cnt = cycle_cnt / 8;   // single thread mode (other 7 threads unutilized)
  #endif

  for (int n = 0; n < N_REC; n++) bm_printf("Recording %d: class %d (%s)\n", n, cls[n], words[cls[n]]);
  if (is_xlr_enabled) bm_printf("Last recording: %d lstm_core cycles\n", *XREG(CYCLES_REG_IDX));
  bm_printf("\n *** %d recordings: %d K5 effective cycles, %d per recording ***\n\n", N_REC, cycle_cnt, cycle_cnt / N_REC);

  dump_results();

  bm_printf("\nNow check the logits against Python: python3 $MY_K5_PROJ/sw/apps/lstm_xlr/check_lstm.py\n");

  bm_quit_app();   // flag to trigger execution termination
  return 0;
}
