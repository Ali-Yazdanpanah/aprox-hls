/*
 * Matched ScaleHLS input kernel.
 *
 * ScaleHLS's Clang/Polygeist input path is first tested with int8_t physical
 * storage for logical signed-int4 weights.  Values are constrained to [-8, 7].
 * This representation limitation is recorded in the comparison; it is not
 * presented as physically packed W4 storage.
 */
#include <stdint.h>

#define K 26
#define N 8

void projection(const int8_t x[K], const int8_t w[K][N], int32_t y[N]) {
  for (int n = 0; n < N; ++n) {
    int32_t acc = 0;
    for (int k = 0; k < K; ++k)
      acc += (int32_t)x[k] * (int32_t)w[k][n];
    y[n] = acc;
  }
}

