// Xenithium · host reference of the decode W4A16 GEMM on the packed W4 blocks the kernels read.
#include <cstdint>
// Host-only (no SYCL): the tests and the CPU kernel gates check the row-shape GEMM, its k-split order and
// the swiglu epilogue without compiling device code.
//
// a: bf16 bits [rows][k]; w_packed: uint8 [k/128][n/16][1024] (pack_w4_gptq); scales_f16: fp16 bits [k/128][n].
// c: fp32 [rows][n]. Per 128-k group the exact sum of bf16 x (code - 8) is rounded to fp32 once, times the
// group's fp16 scale in fp32, groups in k-split part order; the parts are summed in part order. This is the
// contract the GPU body follows (its DPAS sums round in their own fp32 order, so real data compares within a
// bound and power-of-two inputs compare bit for bit).
namespace xenithium::kernels {

void w4a16_rows_ref(const uint16_t *a, const uint8_t *w_packed, const uint16_t *scales_f16, int rows, int n, int k,
                    int ksplit, float *c);

// The [gate | up] GEMM with swiglu in its epilogue: w_packed / scales cover n = 2 * n_half columns.
// h: bf16 bits [rows][n_half] = bf16(bf16(silu(bf16(g))) * bf16(u)).
void w4a16_rows_swiglu_ref(const uint16_t *a, const uint8_t *w_packed, const uint16_t *scales_f16, int rows, int n_half,
                           int k, int ksplit, uint16_t *h);

}  // namespace xenithium::kernels
