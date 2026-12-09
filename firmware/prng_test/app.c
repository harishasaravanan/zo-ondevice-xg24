#include <stdio.h>
#include <stdint.h>

#define N 2278
static int8_t z[N];

static uint32_t zo_next(uint32_t s)
{
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

static uint32_t zo_fill(int8_t *out, uint32_t n, uint32_t seed, uint32_t step, uint32_t i)
{
  uint32_t s = seed ^ (step * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu);
  uint32_t word = 0;
  if (s == 0) s = 1u;
  for (int k = 0; k < 4; k++) s = zo_next(s);
  for (uint32_t k = 0; k < n; k++) {
    if ((k & 31u) == 0) { s = zo_next(s); word = s; }
    out[k] = ((word >> (k & 31u)) & 1u) ? 1 : -1;
  }
  return s;
}

static void show(uint32_t seed, uint32_t step, uint32_t i)
{
  uint32_t last = zo_fill(z, N, seed, step, i);
  int sum = 0;
  for (int k = 0; k < N; k++) sum += z[k];
  printf("%lu %lu %lu last=0x%08lx sum=%d first8=", (unsigned long)seed,
         (unsigned long)step, (unsigned long)i, (unsigned long)last, sum);
  for (int k = 0; k < 8; k++) { if (k) printf(","); printf("%d", z[k]); }
  printf(" last4=");
  for (int k = N - 4; k < N; k++) { if (k > N - 4) printf(","); printf("%d", z[k]); }
  printf("\n");
}

void app_init(void)
{
  printf("\n=== PRNG test ===\n");
  show(1u, 0u, 0u);
  show(12345u, 7u, 3u);
  show(0xDEADBEEFu, 100000u, 9u);
  printf("=== PRNG test done ===\n");
}

void app_process_action(void)
{
}
