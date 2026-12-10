{
  uint32_t sp;
  __asm volatile("mov %0, sp" : "=r"(sp));
  for (volatile uint32_t *a = (uint32_t *)0x20000000; a < (uint32_t *)(sp - 64); a++) *a = 0xA5A5A5A5u;
  for (int step = 0; step <= STEPS; step++) {
    if (step > 0) {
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
    }
    if (step % EVAL_EVERY == 0) {
      float tot = 0.0f;
      for (int k = 0; k < NP; k++) PP[k] = P[k];
      for (int off = 0; off < NV; off += BS) {
        int n = (NV - off < BS) ? NV - off : BS;
        for (int s = 0; s < n; s++) idxs[s] = NA + off + s;
        load_cols(n); hidden();
        tot += batch_loss(n) * n;
      }
      float v = evaluate(NA, NV);
      if (v > best_val) { best_val = v; best_test = evaluate(NA + NV, NT); }
      printf("R5 step %d val_loss %.4f val %.2f\n", step, (double)(tot / NV), (double)v);
    }
  }
  const uint32_t *a = (const uint32_t *)0x20000000;
  while (*a == 0xA5A5A5A5u) a++;
  printf("test_at_best %.2f peak_stack %lu of 4096\nDONE\n", (double)best_test, (unsigned long)(0x20001000u - (uint32_t)a));
  return;
}
