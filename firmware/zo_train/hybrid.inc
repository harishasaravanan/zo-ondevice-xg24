{
  static float16_t Pb[NP];
  for (int k = 0; k < NP; k++) Pb[k] = P[k];
  for (int step = 1; step <= STEPS; step++) {
    for (int s = 0; s < BS; s++) { brng = xs(brng); idxs[s] = (int)(brng % (uint32_t)NA); }
    load_cols(BS); hidden();
    for (int k = 0; k < NP; k++) gacc[k] = 0.0f;
    for (int i = 0; i < Q; i++) {
      zo_fill(zv[i], NP, ZSEED, (uint32_t)step, (uint32_t)i);
      for (int k = 0; k < NP; k++) PP[k] = (float16_t)((float)P[k] + MU * zv[i][k]);
      float lp = batch_loss(BS);
      for (int k = 0; k < NP; k++) PP[k] = (float16_t)((float)P[k] - MU * zv[i][k]);
      float c = (lp - batch_loss(BS)) / (2.0f * MU);
      for (int k = 0; k < NP; k++) gacc[k] += c * zv[i][k];
    }
    for (int k = 0; k < NP; k++) {
      vel[k] = BETA * vel[k] + gacc[k] / (float)Q;
      P[k] = (float16_t)((float)P[k] - LR * vel[k]);
    }
    if (step % EVAL_EVERY == 0) {
      float v = evaluate(NA, NV);
      if (v > best_val) {
        best_val = v; best_test = evaluate(NA + NV, NT);
        for (int k = 0; k < NP; k++) Pb[k] = P[k];
      }
    }
  }
  float hmax = 0.0f, lmax = 0.0f, wmax = 0.0f;
  for (int off = 0; off < NA + NV + NT; off += BS) {
    int n = (NA + NV + NT - off < BS) ? NA + NV + NT - off : BS;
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
  float qt = eval_q(NA + NV, NT);
  printf("HYBRID seed %u fp16_test %.2f int8_test %.2f\nDONE\n", (unsigned)ZSEED, (double)best_test, (double)qt);
  return;
}
