#include <assert.h>
#include <pthread.h>
#include <stdio.h>

#include <cmath>
#include <cstdlib>

#include "../matmul.h"
#include "common.h"

namespace matmul {
void MatmulOperator::mat_mul_loop_unrolling(struct matmul_params *params) {
    const struct matrix *A = &params->A, *B = &params->B, *C = &params->C;
    const int block_size = params->block_size;  // block_size = 32
    float *scale = params->scales, *offset = params->offset;

    quantize_fp32_to_int8(A->data_ptr, A->int8_data_ptr, params->A_scales, A->row * A->column, block_size);

    int m = C->row, n = C->column, k = A->column;
    // A: m x k; B: n x k; C: m x n
    for (int row = 0; row < m; row++) {
        for (int col = 0; col < n; col += 4) {
            float acc0 = 0;
            float acc1 = 0;
            float acc2 = 0;
            float acc3 = 0;
            // Compute each block
            for (int ch = 0; ch < k;) {
                // pointer of the int8 activation
                const signed char *a_int8 = &A->int8_data_ptr[row * k + ch];
                // pointer of the int4 weights
                uint8_t *w0_int4 = &B->int4_data_ptr[(col * k + ch) / 2];
                uint8_t *w1_int4 = &B->int4_data_ptr[((col + 1) * k + ch) / 2];
                uint8_t *w2_int4 = &B->int4_data_ptr[((col + 2) * k + ch) / 2];
                uint8_t *w3_int4 = &B->int4_data_ptr[((col + 3) * k + ch) / 2];
                // scale of activation
                float s_a = params->A_scales[(row * k + ch) / block_size];
                // scale of weight
                float s_w0 = params->scales[(col * k + ch) / block_size];
                float s_w1 = params->scales[((col + 1) * k + ch) / block_size];
                float s_w2 = params->scales[((col + 2) * k + ch) / block_size];
                float s_w3 = params->scales[((col + 3) * k + ch) / block_size];
#ifdef QM_ARM
                // order of weights with QM_ARM:
                // origin order: (w0,w1), (w2,w3), (w4,w5), (w6,w7), (w8, w9), ... (w30,w31)
                // QM_ARM order: (w0,w16),(w1,w17),(w2,w18),(w3,w19),(w4, w20),... (w15,w31)
                //               |--|
                //               4 bits
                //               |------|
                //               8 bits (byte)
                //            low|----------------------------------------------------------|high
                //               0                         128 bit                         127
                // process 16 bytes of weigths (128 bit) = 1 block for each of unrolled `col`
                // intermediate variable to store sum of integer multiplication and accumulation
                int intermediate_sum0 = 0, intermediate_sum1 = 0, intermediate_sum2 = 0, intermediate_sum3 = 0;
                for (int qj = 0; qj < 16; qj++) {
                    // TODO: decode a packed byte into two int8 in the range of (-8, 7)

                    // TODO: int8 multiply and accumulate operation
                }
                // dequantize the sum into floating point
                acc0 += (float)intermediate_sum0 * s_a * s_w0;
                acc1 += (float)intermediate_sum1 * s_a * s_w1;
                acc2 += (float)intermediate_sum2 * s_a * s_w2;
                acc3 += (float)intermediate_sum3 * s_a * s_w3;
                ch += block_size;
#endif
#ifdef QM_x86
                // scales of the second block
                float s_w0_2nd = params->scales[(col * k + ch) / block_size + 1];
                float s_w1_2nd = params->scales[((col + 1) * k + ch) / block_size + 1];
                float s_w2_2nd = params->scales[((col + 2) * k + ch) / block_size + 1];
                float s_w3_2nd = params->scales[((col + 3) * k + ch) / block_size + 1];
                float s_a_2nd = params->A_scales[(row * k + ch) / block_size + 1];
                // order of weights with QM_x86:
                // origin order: (w0,w1), (w2,w3), (w4,w5), (w6,w7), (w8, w9), ... (w62,w63)
                // QM_ARM order: (w0,w32),(w1,w33),(w2,w34),(w3,w35),(w4, w36),... (w31,w63)
                //               |--|
                //               4 bits
                //               |------|
                //               8 bits (byte)
                //            low|----------------------------------------------------------|high
                //               0                         256 bit
                // process 32 bytes of weigths (256 bit) = 2 blocks for each of unrolled `col`
                // intermediate variable to store sum of integer multiplication and accumulation
                int intermediate_sum0 = 0, intermediate_sum1 = 0, intermediate_sum2 = 0, intermediate_sum3 = 0;
                int intermediate_sum0_2nd = 0, intermediate_sum1_2nd = 0, intermediate_sum2_2nd = 0,
                    intermediate_sum3_2nd = 0;
                // TODO
                for (int q = 0; q < 32; q += 4) {
                    // q
                    {
                        uint8_t b0 = w0_int4[q];
                        uint8_t b1 = w1_int4[q];
                        uint8_t b2 = w2_int4[q];
                        uint8_t b3 = w3_int4[q];

                        int8_t w0_lo = (int8_t)((b0 & 0xF) - 8);
                        int8_t w1_lo = (int8_t)((b1 & 0xF) - 8);
                        int8_t w2_lo = (int8_t)((b2 & 0xF) - 8);
                        int8_t w3_lo = (int8_t)((b3 & 0xF) - 8);

                        int8_t w0_hi = (int8_t)(((b0 >> 4) & 0xF) - 8);
                        int8_t w1_hi = (int8_t)(((b1 >> 4) & 0xF) - 8);
                        int8_t w2_hi = (int8_t)(((b2 >> 4) & 0xF) - 8);
                        int8_t w3_hi = (int8_t)(((b3 >> 4) & 0xF) - 8);

                        int8_t a0 = a_int8[q];
                        int8_t a0_2 = a_int8[q + 32];

                        intermediate_sum0     += a0   * w0_lo;
                        intermediate_sum1     += a0   * w1_lo;
                        intermediate_sum2     += a0   * w2_lo;
                        intermediate_sum3     += a0   * w3_lo;

                        intermediate_sum0_2nd += a0_2 * w0_hi;
                        intermediate_sum1_2nd += a0_2 * w1_hi;
                        intermediate_sum2_2nd += a0_2 * w2_hi;
                        intermediate_sum3_2nd += a0_2 * w3_hi;
                    }

                    // q+1
                    {
                        int qq = q + 1;
                        uint8_t b0 = w0_int4[qq];
                        uint8_t b1 = w1_int4[qq];
                        uint8_t b2 = w2_int4[qq];
                        uint8_t b3 = w3_int4[qq];

                        int8_t w0_lo = (int8_t)((b0 & 0xF) - 8);
                        int8_t w1_lo = (int8_t)((b1 & 0xF) - 8);
                        int8_t w2_lo = (int8_t)((b2 & 0xF) - 8);
                        int8_t w3_lo = (int8_t)((b3 & 0xF) - 8);

                        int8_t w0_hi = (int8_t)(((b0 >> 4) & 0xF) - 8);
                        int8_t w1_hi = (int8_t)(((b1 >> 4) & 0xF) - 8);
                        int8_t w2_hi = (int8_t)(((b2 >> 4) & 0xF) - 8);
                        int8_t w3_hi = (int8_t)(((b3 >> 4) & 0xF) - 8);

                        int8_t a1 = a_int8[qq];
                        int8_t a1_2 = a_int8[qq + 32];

                        intermediate_sum0     += a1   * w0_lo;
                        intermediate_sum1     += a1   * w1_lo;
                        intermediate_sum2     += a1   * w2_lo;
                        intermediate_sum3     += a1   * w3_lo;

                        intermediate_sum0_2nd += a1_2 * w0_hi;
                        intermediate_sum1_2nd += a1_2 * w1_hi;
                        intermediate_sum2_2nd += a1_2 * w2_hi;
                        intermediate_sum3_2nd += a1_2 * w3_hi;
                    }

                    // q+2
                    {
                        int qq = q + 2;
                        uint8_t b0 = w0_int4[qq];
                        uint8_t b1 = w1_int4[qq];
                        uint8_t b2 = w2_int4[qq];
                        uint8_t b3 = w3_int4[qq];

                        int8_t w0_lo = (int8_t)((b0 & 0xF) - 8);
                        int8_t w1_lo = (int8_t)((b1 & 0xF) - 8);
                        int8_t w2_lo = (int8_t)((b2 & 0xF) - 8);
                        int8_t w3_lo = (int8_t)((b3 & 0xF) - 8);

                        int8_t w0_hi = (int8_t)(((b0 >> 4) & 0xF) - 8);
                        int8_t w1_hi = (int8_t)(((b1 >> 4) & 0xF) - 8);
                        int8_t w2_hi = (int8_t)(((b2 >> 4) & 0xF) - 8);
                        int8_t w3_hi = (int8_t)(((b3 >> 4) & 0xF) - 8);

                        int8_t a2 = a_int8[qq];
                        int8_t a2_2 = a_int8[qq + 32];

                        intermediate_sum0     += a2   * w0_lo;
                        intermediate_sum1     += a2   * w1_lo;
                        intermediate_sum2     += a2   * w2_lo;
                        intermediate_sum3     += a2   * w3_lo;

                        intermediate_sum0_2nd += a2_2 * w0_hi;
                        intermediate_sum1_2nd += a2_2 * w1_hi;
                        intermediate_sum2_2nd += a2_2 * w2_hi;
                        intermediate_sum3_2nd += a2_2 * w3_hi;
                    }

                    // q+3
                    {
                        int qq = q + 3;
                        uint8_t b0 = w0_int4[qq];
                        uint8_t b1 = w1_int4[qq];
                        uint8_t b2 = w2_int4[qq];
                        uint8_t b3 = w3_int4[qq];

                        int8_t w0_lo = (int8_t)((b0 & 0xF) - 8);
                        int8_t w1_lo = (int8_t)((b1 & 0xF) - 8);
                        int8_t w2_lo = (int8_t)((b2 & 0xF) - 8);
                        int8_t w3_lo = (int8_t)((b3 & 0xF) - 8);

                        int8_t w0_hi = (int8_t)(((b0 >> 4) & 0xF) - 8);
                        int8_t w1_hi = (int8_t)(((b1 >> 4) & 0xF) - 8);
                        int8_t w2_hi = (int8_t)(((b2 >> 4) & 0xF) - 8);
                        int8_t w3_hi = (int8_t)(((b3 >> 4) & 0xF) - 8);

                        int8_t a3 = a_int8[qq];
                        int8_t a3_2 = a_int8[qq + 32];

                        intermediate_sum0     += a3   * w0_lo;
                        intermediate_sum1     += a3   * w1_lo;
                        intermediate_sum2     += a3   * w2_lo;
                        intermediate_sum3     += a3   * w3_lo;

                        intermediate_sum0_2nd += a3_2 * w0_hi;
                        intermediate_sum1_2nd += a3_2 * w1_hi;
                        intermediate_sum2_2nd += a3_2 * w2_hi;
                        intermediate_sum3_2nd += a3_2 * w3_hi;
                    }
                }

                

                // dequantize the sum into floating point
                acc0 += (float)intermediate_sum0 * s_a * s_w0;
                acc0 += (float)intermediate_sum0_2nd * s_a_2nd * s_w0_2nd;
                acc1 += (float)intermediate_sum1 * s_a * s_w1;
                acc1 += (float)intermediate_sum1_2nd * s_a_2nd * s_w1_2nd;
                acc2 += (float)intermediate_sum2 * s_a * s_w2;
                acc2 += (float)intermediate_sum2_2nd * s_a_2nd * s_w2_2nd;
                acc3 += (float)intermediate_sum3 * s_a * s_w3;
                acc3 += (float)intermediate_sum3_2nd * s_a_2nd * s_w3_2nd;
                // process two blocks
                ch += block_size * 2;
#endif
            }
            C->data_ptr[row * n + col] = acc0;
            C->data_ptr[row * n + col + 1] = acc1;
            C->data_ptr[row * n + col + 2] = acc2;
            C->data_ptr[row * n + col + 3] = acc3;
        }
    }
};
}  // namespace matmul
