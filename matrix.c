#include "matrix.h"
#include <stdint.h>
#include <stdlib.h>

#define AT(a,i,j) ((a).data[(i)*(a).rs + (j)*(a).cs])

AxMatrix ax_alloc(size_t rows, size_t cols) {
    if (!rows || !cols || rows > PTRDIFF_MAX / sizeof(double) / cols)
        return (AxMatrix){0};
    return ax_view(calloc(rows * cols, sizeof(double)), rows, cols);
}

int ax_matmul(AxMatrix dst, AxMatrix a, AxMatrix b) {
    if (!dst.data || !a.data || !b.data || a.cols != b.rows ||
        dst.rows != a.rows || dst.cols != b.cols) return -1;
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
