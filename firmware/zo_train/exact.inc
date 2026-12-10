{
  const float lrs[5] = {3e-5f, 1e-4f, 3e-4f, 1e-3f, 3e-3f};
  static float g[NP];
  for (int r = 0; r < 5; r++) {
    for (int k = 0; k < NP; k++) { P[k] = (float16_t)(k < 192 ? W2_INIT[k] : B2_INIT[k - 192]); vel[k] = 0.0f; }
    brng = 99991u;
    float bv = evaluate(NA, NV), bt = evaluate(NA + NV, NT);
    for (int step = 1; step <= STEPS; step++) {
      for (int s = 0; s < BS; s++) { brng = xs(brng); idxs[s] = (int)(brng % (uint32_t)NA); }
      load_cols(BS); hidden();      for (int k = 0; k < NP; k++) { PP[k] = P[k]; g[k] = 0.0f; }
      sl_math_mvp_matrix_mult_f16(&MW2, &MH, &MZ);
      for (int s = 0; s < BS; s++) {
        float l[6], m = -1e30f, sum = 0.0f;
        for (int c = 0; c < 6; c++) { l[c] = lg_at(c, s); if (l[c] > m) m = l[c]; }
        for (int c = 0; c < 6; c++) { l[c] = expf(l[c] - m); sum += l[c]; }
        for (int c = 0; c < 6; c++) {
          float e = (l[c] / sum - (c == LABELS[idxs[s]] ? 1.0f : 0.0f)) / (float)BS;
          for (int j = 0; j < 32; j++) g[c * 32 + j] += e * (float)Hc[j * BS + s];
          g[192 + c] += e;
        }
      }
      for (int k = 0; k < NP; k++) { vel[k] = BETA * vel[k] + g[k]; P[k] = (float16_t)((float)P[k] - lrs[r] * vel[k]); }
      if (step % EVAL_EVERY == 0) {
        float v = evaluate(NA, NV);
        if (v > bv) { bv = v; bt = evaluate(NA + NV, NT); }
      }
    }
    printf("EXACT lr %.5f best_val %.2f test_at_best %.2f\n", (double)lrs[r], (double)bv, (double)bt);
  }
  printf("DONE\n");
  return;
}
