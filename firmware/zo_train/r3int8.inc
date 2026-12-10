{
  static volatile int8_t w[6][32], x[32];
  int32_t y[2][6];
  int ok = 1;
  for (int j = 0; j < 32; j++) x[j] = (int8_t)(j - 16);
  for (int c = 0; c < 6; c++) for (int j = 0; j < 32; j++) w[c][j] = (int8_t)((c * 7 + j * 3) % 31 - 15);
  for (int r = 0; r < 2; r++) {
    if (r == 1) w[2][5] = (int8_t)(w[2][5] + 10);
    for (int c = 0; c < 6; c++) {
      y[r][c] = 0;
      for (int j = 0; j < 32; j++) y[r][c] += (int32_t)w[c][j] * x[j];
    }
  }
  for (int c = 0; c < 6; c++) {
    long diff = (long)(y[1][c] - y[0][c]), want = (c == 2) ? -110 : 0;
    if (diff != want) ok = 0;
    printf("c%d diff %ld want %ld\n", c, diff, want);
  }
  printf("R3 INT8 %s\nDONE\n", ok ? "PASS" : "FAIL");
  return;
}
