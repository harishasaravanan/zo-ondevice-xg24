{
  static int8_t z[NP];
  float hmax = 0.0f, lmax = 0.0f, wmax = 0.0f;
  for (int off = 0; off < NA; off += BS) {
    int n = (NA - off < BS) ? NA - off : BS;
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
  for (int k = 0; k < NP; k++) vel[k] = 0.0f;
  brng = 99991u;
  printf("READY\n");
  for (int i = 0; i < 10; i++) sl_udelay_wait(1000000);
  for (int step = 1; step <= 1240; step++) {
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
    for (int k = 0; k < NP; k++) {
      vel[k] = BETA * vel[k] + gacc[k] / 10.0f;
      if (k < 192) Wq[k] = sat((Wq[k] * sw - LR * vel[k]) / sw, -127.0f);
      else bq[k - 192] -= LR * vel[k];
    }
  }
  printf("ENDRUN\n");
  printf("INT8ENERGY steps 1240 val %.2f\nDONE\n", (double)eval_q(NA, NV));
  while (1) { EMU_EnterEM1(); }
}
