{
  static float16_t Pb[NP];
  for (int mode = 0; mode < 2; mode++) {
    const char *nm = mode ? "exact" : "fp16";
    for (int k = 0; k < NP; k++) { P[k] = (float16_t)(k < 192 ? W2_INIT[k] : B2_INIT[k - 192]); vel[k] = 0.0f; Pb[k] = P[k]; }
    brng = 99991u;
    float bv = evaluate(NA, NV), bt = evaluate(NA + NV, NT);
    for (int step = 1; step <= STEPS; step++) {
      for (int s = 0; s < BS; s++) { brng = xs(brng); idxs[s] = (int)(brng % (uint32_t)NA); }
      load_cols(BS); hidden();
      for (int k = 0; k < NP; k++) gacc[k] = 0.0f;
      if (mode == 0) {
        for (int i = 0; i < Q; i++) {
          zo_fill(zv[i], NP, ZSEED, (uint32_t)step, (uint32_t)i);
          for (int k = 0; k < NP; k++) PP[k] = (float16_t)((float)P[k] + MU * zv[i][k]);
          float lp = batch_loss(BS);
          for (int k = 0; k < NP; k++) PP[k] = (float16_t)((float)P[k] - MU * zv[i][k]);
          float c = (lp - batch_loss(BS)) / (2.0f * MU);
          for (int k = 0; k < NP; k++) gacc[k] += c * zv[i][k];
        }
        for (int k = 0; k < NP; k++) gacc[k] /= (float)Q;
      } else {
        for (int k = 0; k < NP; k++) PP[k] = P[k];
        sl_math_mvp_matrix_mult_f16(&MW2, &MH, &MZ);
        for (int s = 0; s < BS; s++) {
          float l[6], m = -1e30f, sum = 0.0f;
          for (int c = 0; c < 6; c++) { l[c] = lg_at(c, s); if (l[c] > m) m = l[c]; }
          for (int c = 0; c < 6; c++) { l[c] = expf(l[c] - m); sum += l[c]; }
          for (int c = 0; c < 6; c++) {
            float e = (l[c] / sum - (c == LABELS[idxs[s]] ? 1.0f : 0.0f)) / (float)BS;
            for (int j = 0; j < 32; j++) gacc[c * 32 + j] += e * (float)Hc[j * BS + s];
            gacc[192 + c] += e;
          }
        }
      }
      float rate = mode ? 1e-3f : LR;
      for (int k = 0; k < NP; k++) { vel[k] = BETA * vel[k] + gacc[k]; P[k] = (float16_t)((float)P[k] - rate * vel[k]); }
      if (step % EVAL_EVERY == 0) {
        float v = evaluate(NA, NV);
        printf("C %s %d %.2f\n", nm, step, (double)v);
        if (v > bv) { bv = v; bt = evaluate(NA + NV, NT); for (int k = 0; k < NP; k++) Pb[k] = P[k]; }
      }
    }
    printf("T %s best_val %.2f test %.2f\n", nm, (double)bv, (double)bt);
    if (mode == 0) {
      float hmax = 0.0f, lmax = 0.0f, wmax = 0.0f;
      for (int off = 0; off < NA; off += BS) {
        int n = (NA - off < BS) ? NA - off : BS;
        for (int s = 0; s < n; s++) idxs[s] = off + s;
        load_cols(n); hidden();
        for (int s = 0; s < n; s++) {
          for (int j = 0; j < 32; j++) if ((float)Hc[j * BS + s] > hmax) hmax = (float)Hc[j * BS + s];
          for (int c = 0; c < 6; c++) {
            float v = (float)Pb[192 + c];
            for (int j = 0; j < 32; j++) v += (float)Pb[c * 32 + j] * (float)Hc[j * BS + s];
            if (fabsf(v) > lmax) lmax = fabsf(v);
          }
        }
      }
      for (int k = 0; k < 192; k++) if (fabsf((float)Pb[k]) > wmax) wmax = fabsf((float)Pb[k]);
      sw = wmax > 0.0f ? wmax / 127.0f : 1.0f; sh = 2.0f * hmax / 127.0f; sl = 2.0f * lmax / 127.0f;
      for (int k = 0; k < 192; k++) Wq[k] = sat((float)Pb[k] / sw, -127.0f);
      for (int c = 0; c < 6; c++) bq[c] = (float)Pb[192 + c];
      printf("T hybrid val %.2f test %.2f\n", (double)eval_q(NA, NV), (double)eval_q(NA + NV, NT));
    }
  }
  for (int k = 0; k < NP; k++) vel[k] = 0.0f;
  brng = 99991u;
  int8_train();
  return;
}
