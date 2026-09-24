// C testbench for dot26: the same data as the RTL testbenches (a[k] = k+1, b[k] = 2k-3).
#include <cstdio>
extern "C" void dot26(const int lhs[26], const int rhs[26], int *result);
int main() {
  int a[26], b[26], r = 0, expected = 0;
  for (int k = 0; k < 26; k++) { a[k] = k + 1; b[k] = 2 * k - 3; expected += a[k] * b[k]; }
  dot26(a, b, &r);
  std::printf("result=%d expected=%d\n", r, expected);
  return r == expected ? 0 : 1;
}
