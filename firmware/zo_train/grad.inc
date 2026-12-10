{
  static float g[NP];
  for (int s = 0; s < BS; s++) idxs[s] = s;
  for (int k = 0; k < NP; k++) PP[k] = P[k];
  load_cols(BS); hidden();
  printf("GRAD loss %.6f\n", (double)batch_loss(BS));
  for (int s = 0; s < BS; s++) {
    float l[6], m = -1e30f, sum = 0.0f;
    for (int c = 0; c < 6; c++) { l[c] = lg_at(c, s); if (l[c] > m) m = l[c]; }
    for (int c = 0; c < 6; c++) { l[c] = expf(l[c] - m); sum += l[c]; }
    for (int c = 0; c < 6; c++) {
      float e = (l[c] / sum - (c == LABELS[s] ? 1.0f : 0.0f)) / (float)BS;
      for (int j = 0; j < 32; j++) g[c * 32 + j] += e * (float)Hc[j * BS + s];
      g[192 + c] += e;
    }
  }
  for (int k = 0; k < NP; k++) printf("g %d %.6e\n", k, (double)g[k]);
  printf("DONE\n");
  return;
}
