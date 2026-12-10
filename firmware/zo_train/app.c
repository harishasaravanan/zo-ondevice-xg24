#include "sl_math_mvp.h"
#include "sl_common.h"
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include "zo_data.h"

#define BS     32
#define NP     198
#define Q      5
#define MU     0.01f
#define LR     1.0e-4f
#define BETA   0.9f
#define STEPS  4000
#define EVAL_EVERY 80
#define ZSEED  0u

static float16_t W1[32 * 64] SL_ATTRIBUTE_ALIGN(4);
static float16_t B1[32]      SL_ATTRIBUTE_ALIGN(4);
static float16_t P[NP]       SL_ATTRIBUTE_ALIGN(4);
static float16_t PP[NP]      SL_ATTRIBUTE_ALIGN(4);
static float16_t Xc[64 * BS] SL_ATTRIBUTE_ALIGN(4);
static float16_t Hc[32 * BS] SL_ATTRIBUTE_ALIGN(4);
static float16_t Zc[6 * BS]  SL_ATTRIBUTE_ALIGN(4);
static sl_math_matrix_f16_t M1, MX, MH, MW2, MZ;
static int8_t zv[Q][NP];
static float vel[NP];
static float gacc[NP];
static int idxs[BS];
static uint32_t brng = 99991u;

static uint32_t xs(uint32_t s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static void zo_fill(int8_t *out, uint32_t n, uint32_t seed, uint32_t step, uint32_t i)
{
  uint32_t s = seed ^ (step * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu);
  uint32_t word = 0;
  if (s == 0) s = 1u;
  for (int k = 0; k < 4; k++) s = xs(s);
  for (uint32_t k = 0; k < n; k++) {
    if ((k & 31u) == 0) { s = xs(s); word = s; }
    out[k] = ((word >> (k & 31u)) & 1u) ? 1 : -1;
  }
}

static void load_cols(int n)
{
  for (int j = 0; j < 64; j++) {
    for (int s = 0; s < BS; s++) {
      Xc[j * BS + s] = (s < n)
        ? (float16_t)((float)FEATS[idxs[s] * 64 + j] * (float)FEAT_SCALE)
        : (float16_t)0.0f;
    }
  }
}

static void hidden(void)
{
  sl_math_mvp_matrix_mult_f16(&M1, &MX, &MH);
  for (int i = 0; i < 32; i++) {
    for (int s = 0; s < BS; s++) {
      float v = (float)Hc[i * BS + s] + (float)B1[i];
      Hc[i * BS + s] = (float16_t)(v < 0.0f ? 0.0f : v);
    }
  }
}

static float lg_at(int c, int s)
{
  return (float)(float16_t)((float)Zc[c * BS + s] + (float)PP[192 + c]);
}

static float batch_loss(int n)
{
  float tot = 0.0f;
  sl_math_mvp_matrix_mult_f16(&MW2, &MH, &MZ);
  for (int s = 0; s < n; s++) {
    float l[6], m = -1e30f, sum = 0.0f;
    for (int c = 0; c < 6; c++) { l[c] = lg_at(c, s); if (l[c] > m) m = l[c]; }
    for (int c = 0; c < 6; c++) sum += expf(l[c] - m);
    tot += logf(sum) + m - l[LABELS[idxs[s]]];
  }
  return tot / (float)n;
}

static int batch_correct(int n)
{
  int ok = 0;
  sl_math_mvp_matrix_mult_f16(&MW2, &MH, &MZ);
  for (int s = 0; s < n; s++) {
    int b = 0;
    for (int c = 1; c < 6; c++) if (lg_at(c, s) > lg_at(b, s)) b = c;
    if (b == LABELS[idxs[s]]) ok++;
  }
  return ok;
}

static float evaluate(int start, int count)
{
  int ok = 0;
  for (int k = 0; k < NP; k++) PP[k] = P[k];
  for (int off = 0; off < count; off += BS) {
    int n = (count - off < BS) ? (count - off) : BS;
    for (int s = 0; s < n; s++) idxs[s] = start + off + s;
    load_cols(n);
    hidden();
    ok += batch_correct(n);
  }
  return 100.0f * (float)ok / (float)count;
}

#include "int8.h"
void app_init(void)
{
  for (int k = 0; k < 2048; k++) W1[k] = (float16_t)W1_INIT[k];
  for (int k = 0; k < 32; k++)   B1[k] = (float16_t)B1_INIT[k];
  for (int k = 0; k < 192; k++)  P[k] = (float16_t)W2_INIT[k];
  for (int k = 0; k < 6; k++)    P[192 + k] = (float16_t)B2_INIT[k];
  sl_math_matrix_init_f16(&M1, 32, 64, W1);
  sl_math_matrix_init_f16(&MX, 64, BS, Xc);
  sl_math_matrix_init_f16(&MH, 32, BS, Hc);
  sl_math_matrix_init_f16(&MW2, 6, 32, PP);
  sl_math_matrix_init_f16(&MZ, 6, BS, Zc);

  printf("\n=== ZO train V1 FP16-native: mu=%.3f lr=%.5f q=%d steps=%d ===\n",
         (double)MU, (double)LR, Q, STEPS);
  float best_val = evaluate(NA, NV);
  float best_test = evaluate(NA + NV, NT);
  printf("start val %.2f test %.2f\n", (double)best_val, (double)best_test);

  double unchanged = 0.0;
  float last_loss = 0.0f;
  for (int step = 1; step <= STEPS; step++) {
    for (int s = 0; s < BS; s++) { brng = xs(brng); idxs[s] = (int)(brng % (uint32_t)NA); }
    load_cols(BS);
    hidden();
    for (int k = 0; k < NP; k++) gacc[k] = 0.0f;
    for (int i = 0; i < Q; i++) {
      zo_fill(zv[i], NP, ZSEED, (uint32_t)step, (uint32_t)i);
      for (int k = 0; k < NP; k++) PP[k] = (float16_t)((float)P[k] + MU * (float)zv[i][k]);
      float lp = batch_loss(BS);
      for (int k = 0; k < NP; k++) PP[k] = (float16_t)((float)P[k] - MU * (float)zv[i][k]);
      float lm = batch_loss(BS);
      float c = (lp - lm) / (2.0f * MU);
      for (int k = 0; k < NP; k++) gacc[k] += c * (float)zv[i][k];
      last_loss = 0.5f * (lp + lm);
    }
    int same = 0;
    for (int k = 0; k < NP; k++) {
      vel[k] = BETA * vel[k] + gacc[k] / (float)Q;
      float16_t nw = (float16_t)((float)P[k] - LR * vel[k]);
      if ((float)nw == (float)P[k]) same++;
      P[k] = nw;
    }
    unchanged += (double)same / (double)NP;
    if (step % EVAL_EVERY == 0) {
      float v = evaluate(NA, NV);
      if (v > best_val) { best_val = v; best_test = evaluate(NA + NV, NT); }
      printf("step %4d loss %.4f val %.2f best_val %.2f test_at_best %.2f\n",
             step, (double)last_loss, (double)v, (double)best_val, (double)best_test);
    }
  }
  printf("DONE best_val %.2f test_at_best %.2f unchanged_updates %.1f%% fwd_passes %lu\n",
         (double)best_val, (double)best_test, 100.0 * unchanged / (double)STEPS,
         (unsigned long)STEPS * 2UL * Q * BS);
}

void app_process_action(void)
{
}
