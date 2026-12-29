// Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
// Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
// Small OpenMP/AVX helpers for the Grok readout screen: the VM's
// reference BLAS is ~3 GFLOPS, these panel-dot kernels reach ~10+
// on the same shared cores. All float32, row-major.
#include <stdlib.h>
#include <string.h>
#include <omp.h>

// G (d x d, upper triangle) += X^T X, X is (r x d).
void gram_upper(float *G, const float *X, int r, int d) {
    int B = 256;
    float *p = malloc((size_t)d * B * sizeof(float));
    for (int r0 = 0; r0 < r; r0 += B) {
        int b = r - r0 < B ? r - r0 : B;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < d; i++)
            for (int k = 0; k < b; k++) p[(size_t)i * B + k] = X[(size_t)(r0 + k) * d + i];
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < d; i++) {
            float *pi = p + (size_t)i * B;
            for (int j = i; j < d; j++) {
                float *pj = p + (size_t)j * B;
                float s = 0;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < b; k++) s += pi[k] * pj[k];
                G[(size_t)i * d + j] += s;
            }
        }
    }
    free(p);
}

// C (dx x dy) += X^T Y, X is (r x dx), Y is (r x dy).
void cross_gram(float *C, const float *X, const float *Y, int r, int dx, int dy) {
    int B = 256;
    float *px = malloc((size_t)dx * B * sizeof(float));
    float *py = malloc((size_t)dy * B * sizeof(float));
    for (int r0 = 0; r0 < r; r0 += B) {
        int b = r - r0 < B ? r - r0 : B;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < dx; i++)
            for (int k = 0; k < b; k++) px[(size_t)i * B + k] = X[(size_t)(r0 + k) * dx + i];
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < dy; j++)
            for (int k = 0; k < b; k++) py[(size_t)j * B + k] = Y[(size_t)(r0 + k) * dy + j];
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < dx; i++) {
            float *pi = px + (size_t)i * B;
            for (int j = 0; j < dy; j++) {
                float *pj = py + (size_t)j * B;
                float s = 0;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < b; k++) s += pi[k] * pj[k];
                C[(size_t)i * dy + j] += s;
            }
        }
    }
    free(px); free(py);
}

// C (r x dy) = X (r x dx) @ W (dx x dy). C overwritten.
void gemm(float *C, const float *X, const float *W, int r, int dx, int dy) {
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < r; i++) {
        const float *xi = X + (size_t)i * dx;
        float *ci = C + (size_t)i * dy;
        for (int j = 0; j < dy; j++) ci[j] = 0;
        for (int k = 0; k < dx; k++) {
            float a = xi[k];
            const float *wk = W + (size_t)k * dy;
            #pragma omp simd
            for (int j = 0; j < dy; j++) ci[j] += a * wk[j];
        }
    }
}

// G (stride sg, upper) -= X^T X, X is (r x d). For Cholesky update.
static void gram_upper_stride_sub(float *G, int sg, const float *X, int r, int d) {
    int B = 256;
    float *p = malloc((size_t)d * B * sizeof(float));
    for (int r0 = 0; r0 < r; r0 += B) {
        int b = r - r0 < B ? r - r0 : B;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < d; i++)
            for (int k = 0; k < b; k++) p[(size_t)i * B + k] = X[(size_t)(r0 + k) * d + i];
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < d; i++) {
            float *pi = p + (size_t)i * B;
            for (int j = i; j < d; j++) {
                float *pj = p + (size_t)j * B;
                float s = 0;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < b; k++) s += pi[k] * pj[k];
                G[(size_t)i * sg + j] -= s;
            }
        }
    }
    free(p);
}

// In-place upper Cholesky: A (d x d, upper triangle in) -> U with
// A = U^T U. Returns 0 on success, 1 if not positive definite.
int chol_upper(float *A, int d) {
    int B = 128;
    for (int k0 = 0; k0 < d; k0 += B) {
        int b = d - k0 < B ? d - k0 : B;
        // factor diagonal block
        for (int i = 0; i < b; i++) {
            float *row = A + (size_t)(k0 + i) * d + k0;
            float s = row[i];
            for (int k = 0; k < i; k++) {
                float u = A[(size_t)(k0 + k) * d + k0 + i];
                s -= u * u;
            }
            if (s <= 0) return 1;
            row[i] = __builtin_sqrtf(s);
            float inv = 1.0f / row[i];
            for (int j = i + 1; j < b; j++) {
                float t = row[j];
                for (int k = 0; k < i; k++)
                    t -= A[(size_t)(k0 + k) * d + k0 + i] * A[(size_t)(k0 + k) * d + k0 + j];
                row[j] = t * inv;
            }
        }
        int rest = d - k0 - b;
        if (rest <= 0) break;
        // U12 = U11^{-T} A12, column by column (forward substitution)
        #pragma omp parallel for schedule(dynamic, 64)
        for (int j = 0; j < rest; j++) {
            int col = k0 + b + j;
            for (int i = 0; i < b; i++) {
                float t = A[(size_t)(k0 + i) * d + col];
                for (int k = 0; k < i; k++)
                    t -= A[(size_t)(k0 + k) * d + k0 + i] * A[(size_t)(k0 + k) * d + col];
                A[(size_t)(k0 + i) * d + col] = t / A[(size_t)(k0 + i) * d + k0 + i];
            }
        }
        // trailing update A22 -= U12^T U12; U12 rows are strided in A,
        // copy panel to contiguous (b x rest) first.
        float *panel = malloc((size_t)b * rest * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < b; i++)
            memcpy(panel + (size_t)i * rest, A + (size_t)(k0 + i) * d + k0 + b,
                   rest * sizeof(float));
        gram_upper_stride_sub(A + (size_t)(k0 + b) * d + k0 + b, d, panel, b, rest);
        free(panel);
    }
    return 0;
}
