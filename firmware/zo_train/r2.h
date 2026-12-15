#include <stdint.h>
#include "backbone.h"
static int8_t r2_a1[16 * 128], r2_p1[16 * 32], r2_a2[32 * 32], r2_f0[256], r2_out[64];
static int8_t rq(int32_t acc, int32_t m0, int sh) {
  int64_t v = ((int64_t)acc * m0 + (1LL << (sh - 1))) >> sh;
  return (int8_t)(v < 0 ? 0 : (v > 127 ? 127 : v));
}
static void pool4(const int8_t *in, int8_t *out, int ch, int len) {
  for (int c = 0; c < ch; c++) for (int j = 0; j < len / 4; j++) {
    int8_t m = in[c * len + 4 * j];
    for (int k = 1; k < 4; k++) if (in[c * len + 4 * j + k] > m) m = in[c * len + 4 * j + k];
    out[c * (len / 4) + j] = m;
  }
}
static void conv5(const int8_t *in, int8_t *out, const int8_t *W, const int32_t *B, int cin, int cout, int len, int32_t m0, int sh) {
  for (int co = 0; co < cout; co++) for (int t = 0; t < len; t++) {
    int32_t acc = B[co];
    for (int ci = 0; ci < cin; ci++) for (int k = 0; k < 5; k++) {
      int pos = t + k - 2;
      if (pos >= 0 && pos < len) acc += (int32_t)W[(co * cin + ci) * 5 + k] * in[ci * len + pos];
    }
    out[co * len + t] = rq(acc, m0, sh);
  }
}
static void r2_run(void) {
  int bad = 0, maxd = 0;
  for (int n = 0; n < 100; n++) {
    conv5(&R2_X[n * 1152], r2_a1, R2_W1, R2_B1, 9, 16, 128, R2_M1, R2_S1);
    pool4(r2_a1, r2_p1, 16, 128);
    conv5(r2_p1, r2_a2, R2_W2, R2_B2, 16, 32, 32, R2_M2, R2_S2);
    pool4(r2_a2, r2_f0, 32, 32);
    for (int o = 0; o < 64; o++) {
      int32_t acc = R2_B3[o];
      for (int i = 0; i < 256; i++) acc += (int32_t)R2_W3[o * 256 + i] * r2_f0[i];
      r2_out[o] = rq(acc, R2_M3, R2_S3);
      int d = r2_out[o] - R2_F[n * 64 + o]; if (d < 0) d = -d;
      if (d) bad++;
      if (d > maxd) maxd = d;
    }
  }
  printf("R2 mismatches %d of 6400 max_abs_diff %d\nDONE\n", bad, maxd);
}
