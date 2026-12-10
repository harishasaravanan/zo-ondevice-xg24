{
  for (int mode = 0; mode < 2; mode++) {
    for (int k = 0; k < NP; k++) { P[k] = (float16_t)(k < 192 ? W2_INIT[k] : B2_INIT[k - 192]); vel[k] = 0.0f; }
    brng = 99991u;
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
      if (step % EVAL_EVERY == 0) printf("C %s %d %.2f\n", mode ? "exact" : "fp16", step, (double)evaluate(NA, NV));
    }
  }
  for (int k = 0; k < NP; k++) vel[k] = 0.0f;
  brng = 99991u;
  int8_train();
  return;
}
