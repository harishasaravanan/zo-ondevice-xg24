#include "sl_math_mvp.h"
#include "sl_common.h"
#include <stdio.h>
#include <stdint.h>

#define ROWS 6
#define COLS 32

static float16_t W[ROWS * COLS]  SL_ATTRIBUTE_ALIGN(4);
static float16_t Wp[ROWS * COLS] SL_ATTRIBUTE_ALIGN(4);
static float16_t Wm[ROWS * COLS] SL_ATTRIBUTE_ALIGN(4);
static float16_t X[COLS]  SL_ATTRIBUTE_ALIGN(4);
static float16_t Y[ROWS]  SL_ATTRIBUTE_ALIGN(4);
static float16_t Yp[ROWS] SL_ATTRIBUTE_ALIGN(4);
static float16_t Ym[ROWS] SL_ATTRIBUTE_ALIGN(4);
static int8_t z[ROWS * COLS];
static sl_math_matrix_f16_t M;
static uint32_t rng = 12345u;

static uint32_t xorshift32(void)
{
  rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
  return rng;
}

static void forward(const float16_t *w, float16_t *y)
{
  sl_math_matrix_init_f16(&M, ROWS, COLS, (float16_t *)w);
  sl_status_t s = sl_math_mvp_matrix_vector_mult_f16(&M, X, y);
  if (s != SL_STATUS_OK) {
    printf("MVP error 0x%lx\n", (unsigned long)s);
  }
}

static void print_y(const char *label, const float16_t *y)
{
  printf("%s:", label);
  for (int i = 0; i < ROWS; i++) printf(" %.4f", (double)(float)y[i]);
  printf("\n");
}

void app_init(void)
{
  printf("\n=== R3 test: runtime weight change ===\n");

  // Test 1: all weights 0.5, all inputs 1.0 -> every output should be 16
  for (int j = 0; j < COLS; j++) X[j] = (float16_t)1.0f;
  for (int k = 0; k < ROWS * COLS; k++) W[k] = (float16_t)0.5f;
  forward(W, Y);
  print_y("T1 expect 16 x6      ", Y);

  // Test 2: change row 2 in RAM to 1.0 -> row 2 should become 32
  for (int j = 0; j < COLS; j++) W[2 * COLS + j] = (float16_t)1.0f;
  forward(W, Y);
  print_y("T2 expect row2 = 32  ", Y);

  // Test 3: does a small +/-mu nudge survive the MVP output?
  rng = 777u;
  for (int k = 0; k < ROWS * COLS; k++) {
    W[k] = (float16_t)(((int)(xorshift32() % 1000u) - 500) / 1000.0f);
  }
  for (int j = 0; j < COLS; j++) X[j] = (float16_t)(((j % 9) - 4) * 0.25f);

  const float mus[] = {0.1f, 0.01f, 0.001f, 0.0001f};
  for (int m = 0; m < 4; m++) {
    float mu = mus[m];
    rng = 4242u;
    for (int k = 0; k < ROWS * COLS; k++) z[k] = (xorshift32() & 1u) ? 1 : -1;
    for (int k = 0; k < ROWS * COLS; k++) {
      Wp[k] = (float16_t)((float)W[k] + mu * z[k]);
      Wm[k] = (float16_t)((float)W[k] - mu * z[k]);
    }
    forward(Wp, Yp);
    forward(Wm, Ym);
    printf("mu=%.4f  (row: expected diff / MVP diff)\n", (double)mu);
    for (int i = 0; i < 3; i++) {
      float exp_d = 0.0f;
      for (int j = 0; j < COLS; j++) {
        exp_d += ((float)Wp[i * COLS + j] - (float)Wm[i * COLS + j]) * (float)X[j];
      }
      printf("  row %d: %.5f / %.5f\n", i, (double)exp_d, (double)((float)Yp[i] - (float)Ym[i]));
    }
  }
  printf("=== R3 test done ===\n");
}

void app_process_action(void)
{
}
