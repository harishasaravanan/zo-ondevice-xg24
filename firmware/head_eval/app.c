#include "sl_math_mvp.h"
#include "sl_common.h"
#include <stdio.h>
#include <math.h>
#include "zo_data.h"

static float16_t W1[32 * 64] SL_ATTRIBUTE_ALIGN(4);
static float16_t B1[32] SL_ATTRIBUTE_ALIGN(4);
static float16_t W2[6 * 32] SL_ATTRIBUTE_ALIGN(4);
static float16_t B2[6] SL_ATTRIBUTE_ALIGN(4);
static float16_t X[64] SL_ATTRIBUTE_ALIGN(4);
static float16_t H[32] SL_ATTRIBUTE_ALIGN(4);
static float16_t L[6] SL_ATTRIBUTE_ALIGN(4);
static sl_math_matrix_f16_t M1, M2;

static void forward(int idx, float *lg)
{
  for (int j = 0; j < 64; j++) {
    X[j] = (float16_t)((float)FEATS[idx * 64 + j] * (float)FEAT_SCALE);
  }
  sl_math_mvp_matrix_vector_mult_f16(&M1, X, H);
  for (int i = 0; i < 32; i++) {
    float v = (float)H[i] + (float)B1[i];
    H[i] = (float16_t)(v < 0.0f ? 0.0f : v);
  }
  sl_math_mvp_matrix_vector_mult_f16(&M2, H, L);
  for (int i = 0; i < 6; i++) {
    lg[i] = (float)((float16_t)((float)L[i] + (float)B2[i]));
  }
}

static int argmax(const float *lg)
{
  int b = 0;
  for (int i = 1; i < 6; i++) if (lg[i] > lg[b]) b = i;
  return b;
}

static float xent(const float *lg, int y)
{
  float m = lg[0], s = 0.0f;
  for (int i = 1; i < 6; i++) if (lg[i] > m) m = lg[i];
  for (int i = 0; i < 6; i++) s += expf(lg[i] - m);
  return logf(s) + m - lg[y];
}

static float accuracy(int start, int n)
{
  float lg[6];
  int ok = 0;
  for (int k = 0; k < n; k++) {
    forward(start + k, lg);
    if (argmax(lg) == LABELS[start + k]) ok++;
  }
  return 100.0f * (float)ok / (float)n;
}

void app_init(void)
{
  float lg[6];
  for (int k = 0; k < 2048; k++) W1[k] = (float16_t)W1_INIT[k];
  for (int k = 0; k < 32; k++)   B1[k] = (float16_t)B1_INIT[k];
  for (int k = 0; k < 192; k++)  W2[k] = (float16_t)W2_INIT[k];
  for (int k = 0; k < 6; k++)    B2[k] = (float16_t)B2_INIT[k];
  sl_math_matrix_init_f16(&M1, 32, 64, W1);
  sl_math_matrix_init_f16(&M2, 6, 32, W2);

  printf("\n=== Head eval (FP16, untrained) ===\n");
  printf("split sizes %d %d %d\n", NA, NV, NT);
  printf("BOARD val_acc %.2f test_acc %.2f\n",
         (double)accuracy(NA, NV), (double)accuracy(NA + NV, NT));
  float loss = 0.0f;
  for (int k = 0; k < 32; k++) {
    forward(k, lg);
    loss += xent(lg, LABELS[k]);
  }
  printf("BOARD loss_first32_adapt %.4f\n", (double)(loss / 32.0f));
  printf("BOARD test_pred_first8 [");
  for (int k = 0; k < 8; k++) {
    forward(NA + NV + k, lg);
    printf(k ? ", %d" : "%d", argmax(lg));
  }
  printf("]\n=== done ===\n");
}

void app_process_action(void)
{
}
