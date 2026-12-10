// sympa_xlr.c - Fashion-MNIST MLP 784-64-10 on K5-XBOX, with (XON) or without (XOFF) the sympa_xlr accelerator
// Based on xmemcpy_ref.c.
//
// XMEM layout (all inside the 64 KB XMEM):
//   0x40000000  weights: 852 rows x 64 bytes (row r at +64r, byte j = lane j), spec section 6.1
//   0x4000D800  N_IMG images, 800 bytes apart (784 input bytes, unsigned Q1.7, then 16 bytes of padding)
//   0x4000F400  N_IMG results, 64 bytes apart (10 logits as int32 little endian = 40 bytes)
// Both modes write the logits to XMEM; check_sympa.py compares them with expected.txt from Python.
// Run from $MY_K5_PROJ/sim: python3 gen_sympa_data.py before the run, python3 check_sympa.py after it.

#include <k5_libs.h>

/****************************** MACROS ******************************/

// NOTICE register indexes must match sympa_xlr.sv, this is NOT automated.
#define IMG_ADDR_REG_IDX 0
#define W_ADDR_REG_IDX   1
#define W_ROW0_REG_IDX   2
#define W_NROWS_REG_IDX  3
#define OUT_ADDR_REG_IDX 4
#define START_REG_IDX    5
#define DONE_REG_IDX     6
#define RESULT_REG_IDX   7
#define CYCLES_REG_IDX   8

#define XREG(idx) ((volatile unsigned int *) (XBOX_REGS_BASE_ADDR + (4*(idx))))

#define CMD_LOAD_WEIGHTS 1
#define CMD_RUN          2

// Network and XMEM layout (must match gen_sympa_data.py and check_sympa.py)
#define N_IN    784
#define N_HID   64
#define N_OUT   10
#define N_ROWS  852
#define ROW_B1  0                   // layer-1 bias rows 0 (high byte), 1 (low byte)
#define ROW_W1  2                   // layer-1 weights, row 2+k = input k
#define ROW_B2  (N_IN + 2)          // layer-2 bias rows 786, 787
#define ROW_W2  (N_IN + 4)          // layer-2 weights, row 788+j = hidden unit j

#define N_IMG       5               // images per run (at most 8)
#define IMG_STRIDE  800
#define OUT_STRIDE  64

#define XMEM_W_ADDR    ((unsigned char *) 0x40000000)
#define XMEM_IMG_ADDR  ((unsigned char *) 0x4000D800)
#define XMEM_OUT_ADDR  ((unsigned char *) 0x4000F400)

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
  int f = bm_fopen_w("sympa_test_out.txt");
  bm_start_soc_store_hex_file(f, N_IMG * OUT_STRIDE, 32, XMEM_OUT_ADDR);
  int num_dumped = 0;
  while (num_dumped == 0) num_dumped = bm_check_soc_store_hex_file();
  bm_printf("Dumped %d bytes to sympa_test_out.txt\n", num_dumped);
  bm_fclose(f);
}

//---------------------------------------------------------------------------------------------
// Non accelerated reference: the same integer network as the hardware (bit-exact)

// Weight byte of row r, lane j (int8)
static int wb(int r, int j) { return (signed char) XMEM_W_ADDR[64 * r + j]; }

// 16-bit bias stored as a high-byte row and a low-byte row
static int bias(int row_hi, int j) { return wb(row_hi, j) * 256 + XMEM_W_ADDR[64 * (row_hi + 1) + j]; }

// sigmoid_57: requantize (acc + 256) >> 9 to Q3.4, saturate to +-127, piecewise linear, result Q1.7 (0..128)
static int sigmoid_57(int acc) {
  static const int intercept[7] = {64, 69, 80, 98, 110, 118, 128};
  int z = (acc + 256) >> 9;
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

// One image: x = 784 input bytes, logits written as int32 to out; returns the class (lowest index on ties)
int sympa_nox(unsigned char *x, int *out) {
  int acc[N_HID];
  int h[N_HID];
  for (int j = 0; j < N_HID; j++) acc[j] = bias(ROW_B1, j);
  for (int k = 0; k < N_IN; k++) {
    int xk = x[k];
    unsigned char *row = XMEM_W_ADDR + 64 * (ROW_W1 + k);
    for (int j = 0; j < N_HID; j++) acc[j] += xk * (signed char) row[j];
  }
  for (int j = 0; j < N_HID; j++) h[j] = sigmoid_57(acc[j]);

  int best = 0;
  for (int o = 0; o < N_OUT; o++) {
    int a = bias(ROW_B2, o);
    for (int j = 0; j < N_HID; j++) a += h[j] * wb(ROW_W2 + j, o);
    out[o] = a;
    if (a > out[best]) best = o;
  }
  return best;
}

//---------------------------------------------------------------------------------------------
// Accelerated

void sympa_load_weights_xlr(void) {
  *XREG(W_ADDR_REG_IDX)  = (unsigned int) XMEM_W_ADDR;
  *XREG(W_ROW0_REG_IDX)  = 0;
  *XREG(W_NROWS_REG_IDX) = N_ROWS;
  *XREG(START_REG_IDX)   = CMD_LOAD_WEIGHTS;
  while (!*XREG(DONE_REG_IDX)) { }     // reading DONE = 1 also clears it
}

int sympa_xlr(unsigned char *x, int *out) {
  *XREG(IMG_ADDR_REG_IDX) = (unsigned int) x;
  *XREG(OUT_ADDR_REG_IDX) = (unsigned int) out;
  *XREG(START_REG_IDX)    = CMD_RUN;
  while (!*XREG(DONE_REG_IDX)) { }
  return *XREG(RESULT_REG_IDX);
}

//---------------------------------------------------------------------------------------------

int main() {

  bm_printf("\nSYMPA-Lite Fashion-MNIST MLP 784-64-10\n");

  boolean is_xlr_enabled = FALSE;
  #ifdef XON
  is_xlr_enabled = TRUE;
  #endif
  #ifdef XOFF
  is_xlr_enabled = FALSE;
  #endif
  if (is_xlr_enabled) bm_printf("\nAccelerator Enabled\n\n");
  else                bm_printf("\nAccelerator Disabled\n\n");

  // Load the XMEM hex files (made before the run by gen_sympa_data.py; bm_sys_call("python3 ...") fails
  // in this k5_server version, AttributeError 'win')
  load_hex_to_xmem("sympa_weights_in.txt", N_ROWS * 64,       XMEM_W_ADDR);
  load_hex_to_xmem("sympa_images_in.txt",  N_IMG * IMG_STRIDE, XMEM_IMG_ADDR);

  int start_cycle, end_cycle, cycle_cnt;
  int cls[N_IMG];

  // Weight load into the accelerator (done once, so it is timed apart from the inferences)
  if (is_xlr_enabled) {
    ENABLE_CYCLE_COUNT;
    RESET_CYCLE_COUNT;
    GET_CYCLE_COUNT_START(start_cycle);
    sympa_load_weights_xlr();
    GET_CYCLE_COUNT_END(end_cycle);
    bm_printf("\n *** Weight load: %d K5 cycles ***\n", end_cycle - start_cycle);
  }

  // Inferences
  ENABLE_CYCLE_COUNT;
  RESET_CYCLE_COUNT;
  GET_CYCLE_COUNT_START(start_cycle);
  for (int i = 0; i < N_IMG; i++) {
    unsigned char *x  = XMEM_IMG_ADDR + IMG_STRIDE * i;
    int           *out = (int *) (XMEM_OUT_ADDR + OUT_STRIDE * i);
    if (is_xlr_enabled) cls[i] = sympa_xlr(x, out);
    else                cls[i] = sympa_nox(x, out);
  }
  GET_CYCLE_COUNT_END(end_cycle);
  cycle_cnt = end_cycle - start_cycle;

  #ifndef XON
  cycle_cnt = cycle_cnt / 8;   // single thread mode (other 7 threads unutilized)
  #endif

  for (int i = 0; i < N_IMG; i++) bm_printf("Image %d: class %d\n", i, cls[i]);
  if (is_xlr_enabled) bm_printf("Last image: %d sympa_core cycles\n", *XREG(CYCLES_REG_IDX));
  bm_printf("\n *** %d images: %d K5 effective cycles, %d per image ***\n\n", N_IMG, cycle_cnt, cycle_cnt / N_IMG);

  dump_results();

  bm_printf("\nNow check the logits against expected.txt: python3 $MY_K5_PROJ/sw/apps/sympa_xlr/check_sympa.py\n");

  bm_quit_app();   // flag to trigger execution termination
  return 0;
}
