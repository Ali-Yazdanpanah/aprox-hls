// The K=26 dot product, in C++ for Vitis HLS: array arguments become memory ports.
extern "C" void dot26(const int lhs[26], const int rhs[26], int *result) {
  int acc = 0;
  for (int k = 0; k < 26; k++) {
#pragma HLS PIPELINE off
    acc += lhs[k] * rhs[k];
  }
  *result = acc;
}
