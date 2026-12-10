static int8_t Wq[192], Wp[192], Qh[32 * BS];
static float bq[6], bp[6], sw, sh, sl;
static int8_t sat(float v, float lo) { v = rintf(v); return (int8_t)(v > 127.0f ? 127.0f : (v < lo ? lo : v)); }
static void prep(int n) {
  load_cols(n); hidden();
  for (int k = 0; k < 32 * BS; k++) Qh[k] = sat((float)Hc[k] / sh, -128.0f);
}
static void logits(const int8_t *W, const float *b, int s, float *l) {
  for (int c = 0; c < 6; c++) {
    int32_t a = 0;
    for (int j = 0; j < 32; j++) a += (int32_t)W[c * 32 + j] * Qh[j * BS + s];
    l[c] = (float)sat(((float)a * sw * sh + b[c]) / sl, -128.0f) * sl;
  }
}
static float loss_q(void) {
  float tot = 0.0f;
  for (int s = 0; s < BS; s++) {
    float l[6], m = -1e30f, sum = 0.0f;
    logits(Wp, bp, s, l);
    for (int c = 0; c < 6; c++) if (l[c] > m) m = l[c];
    for (int c = 0; c < 6; c++) sum += expf(l[c] - m);
    tot += logf(sum) + m - l[LABELS[idxs[s]]];
  }
  return tot / BS;
}
static float eval_q(int start, int count) {
  int ok = 0;
  for (int off = 0; off < count; off += BS) {
    int n = (count - off < BS) ? count - off : BS;
    for (int s = 0; s < n; s++) idxs[s] = start + off + s;
    prep(n);
    for (int s = 0; s < n; s++) {
      float l[6]; int best = 0;
      logits(Wq, bq, s, l);
      for (int c = 1; c < 6; c++) if (l[c] > l[best]) best = c;
      ok += (best == LABELS[idxs[s]]);
    }
  }
  return 100.0f * ok / count;
}
static void int8_train(void) {
  static int8_t z[NP];
  float hmax = 0.0f, lmax = 0.0f, wmax = 0.0f;
  for (int off = 0; off < NA + NV + NT; off += BS) {
    int n = (NA + NV + NT - off < BS) ? NA + NV + NT - off : BS;
    for (int s = 0; s < n; s++) idxs[s] = off + s;
    load_cols(n); hidden();
    for (int s = 0; s < n; s++) {
      for (int j = 0; j < 32; j++) if ((float)Hc[j * BS + s] > hmax) hmax = (float)Hc[j * BS + s];
      for (int c = 0; c < 6; c++) {
        float v = B2_INIT[c];
        for (int j = 0; j < 32; j++) v += W2_INIT[c * 32 + j] * (float)Hc[j * BS + s];
        if (fabsf(v) > lmax) lmax = fabsf(v);
      }
    }
  }
  for (int k = 0; k < 192; k++) if (fabsf(W2_INIT[k]) > wmax) wmax = fabsf(W2_INIT[k]);
  sw = wmax / 127.0f; sh = 2.0f * hmax / 127.0f; sl = 2.0f * lmax / 127.0f;
  for (int k = 0; k < 192; k++) Wq[k] = sat(W2_INIT[k] / sw, -127.0f);
  for (int c = 0; c < 6; c++) bq[c] = B2_INIT[c];
  float bv = eval_q(NA, NV), bt = eval_q(NA + NV, NT);
  double unchanged = 0.0;
  printf("INT8 seed %u start val %.2f test %.2f\n", (unsigned)ZSEED, (double)bv, (double)bt);
  for (int step = 1; step <= 2000; step++) {
    for (int s = 0; s < BS; s++) { brng = xs(brng); idxs[s] = (int)(brng % (uint32_t)NA); }
    prep(BS);
    for (int k = 0; k < NP; k++) gacc[k] = 0.0f;
    for (int i = 0; i < 10; i++) {
      float L[2];
      zo_fill(z, NP, ZSEED, (uint32_t)step, (uint32_t)i);
      for (int side = 0; side < 2; side++) {
        int d = side ? -1 : 1;
        for (int k = 0; k < 192; k++) Wp[k] = sat((float)(Wq[k] + d * z[k]), -127.0f);
        for (int c = 0; c < 6; c++) bp[c] = bq[c] + d * sw * z[192 + c];
        L[side] = loss_q();
      }
      for (int k = 0; k < NP; k++) gacc[k] += (L[0] - L[1]) / (2.0f * sw) * z[k];
    }
    int same = 0;
    for (int k = 0; k < NP; k++) {
      vel[k] = BETA * vel[k] + gacc[k] / 10.0f;
      if (k < 192) {
        int8_t nw = sat((Wq[k] * sw - LR * vel[k]) / sw, -127.0f);
        same += (nw == Wq[k]); Wq[k] = nw;
      } else bq[k - 192] -= LR * vel[k];
    }
    unchanged += same / 192.0;
    if (step % 40 == 0) {
      float v = eval_q(NA, NV);
      if (v > bv) { bv = v; bt = eval_q(NA + NV, NT); }
      if (step % 200 == 0) printf("step %d best_val %.2f test_at_best %.2f\n", step, (double)bv, (double)bt);
    }
  }
  printf("INT8 best_val %.2f test_at_best %.2f unchanged %.1f%%\nDONE\n", (double)bv, (double)bt, unchanged / 20.0);
}
