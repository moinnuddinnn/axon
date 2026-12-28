#include "matrix.h"
#include <stdint.h>
#include <stdlib.h>

#define AT(a,i,j) ((a).data[(i)*(a).rs + (j)*(a).cs])

AxMatrix ax_alloc(size_t rows, size_t cols) {
    if (!rows || !cols || rows > PTRDIFF_MAX / sizeof(double) / cols)
        return (AxMatrix){0};
    return ax_view(calloc(rows * cols, sizeof(double)), rows, cols);
}

#if !defined(AXON_SCALAR) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AX_AVX2 1

/* Tile the output columns so repeated row updates stay in L1. Each
   vector lane accumulates one output in the scalar reduction order. */
__attribute__((target("avx2")))
static void rows_avx(AxMatrix dst, AxMatrix a, AxMatrix b) {
    for (size_t base=0; base<b.cols; base+=64) {
        size_t end = b.cols-base < 64 ? b.cols : base+64;
        for (size_t i=0; i<a.rows; i++) {
            size_t j=base;
            for (; j+8<=end; j+=8) {
                __m256d lo=_mm256_setzero_pd(), hi=_mm256_setzero_pd();
                for (size_t k=0; k<a.cols; k++) {
                    __m256d x=_mm256_set1_pd(AT(a,i,k));
                    const double *p=&AT(b,k,j);
                    lo=_mm256_add_pd(lo,_mm256_mul_pd(x,_mm256_loadu_pd(p)));
                    hi=_mm256_add_pd(hi,_mm256_mul_pd(x,_mm256_loadu_pd(p+4)));
                }
                _mm256_storeu_pd(&AT(dst,i,j),lo);
                _mm256_storeu_pd(&AT(dst,i,j+4),hi);
            }
            for (; j<end; j++) {
                double sum=0;
                for (size_t k=0;k<a.cols;k++) sum+=AT(a,i,k)*AT(b,k,j);
                AT(dst,i,j)=sum;
            }
        }
    }
}
#endif

/* Four contiguous dot products share a read of the left operand. */
static void dots(AxMatrix dst, AxMatrix a, AxMatrix b) {
    for (size_t i=0; i<a.rows; ++i) {
        size_t j=0;
        for (; j+4<=b.cols; j+=4) {
            double sums[4]={0};
            for (size_t k=0; k<a.cols; k++)
                for (size_t q=0;q<4;q++)
                    sums[q]+=AT(a,i,k)*AT(b,k,j+q);
            for (size_t q=0;q<4;q++) AT(dst,i,j+q)=sums[q];
        }
        for (; j<b.cols; ++j) {
            double sum=0;
            for (size_t k=0;k<a.cols;k++) sum+=AT(a,i,k)*AT(b,k,j);
            AT(dst,i,j)=sum;
        }
    }
}

int ax_matmul(AxMatrix dst, AxMatrix a, AxMatrix b) {
    if (!dst.data || !a.data || !b.data || a.cols != b.rows ||
        dst.rows != a.rows || dst.cols != b.cols) return -1;
#ifdef AX_AVX2
    if (dst.cs==1 && b.cs==1 && b.cols>=8 && __builtin_cpu_supports("avx2")) {
        rows_avx(dst,a,b);
        return 0;
    }
#endif
    if (a.cs==1 && b.rs==1 && b.cols>=4) {
        dots(dst,a,b);
        return 0;
    }
    for (size_t i=0; i<a.rows; ++i)
        for (size_t j=0; j<b.cols; ++j) {
            double sum = 0;
            for (size_t k=0; k<a.cols; ++k) sum += AT(a,i,k) * AT(b,k,j);
            AT(dst,i,j) = sum;
        }
    return 0;
}

int ax_colsum(AxMatrix dst, AxMatrix a) {
    if (!dst.data || !a.data || dst.rows != 1 || dst.cols != a.cols) return -1;
    for (size_t j=0; j<a.cols; ++j) {
        double sum = 0;
        for (size_t i=0; i<a.rows; ++i) sum += AT(a,i,j);
        AT(dst,0,j) = sum;
    }
    return 0;
}

static int apply(AxMatrix dst, AxMatrix src, int multiply) {
    if (!dst.data || !src.data) return -1;
    if (src.rows == 1) src.rs = 0;
    else if (src.rows != dst.rows) return -1;
    if (src.cols == 1) src.cs = 0;
    else if (src.cols != dst.cols) return -1;
    for (size_t i=0; i<dst.rows; ++i)
        for (size_t j=0; j<dst.cols; ++j) {
            if (multiply) AT(dst,i,j) *= AT(src,i,j);
            else AT(dst,i,j) += AT(src,i,j);
        }
    return 0;
}

int ax_add(AxMatrix dst, AxMatrix src) { return apply(dst, src, 0); }
int ax_mul(AxMatrix dst, AxMatrix src) { return apply(dst, src, 1); }
