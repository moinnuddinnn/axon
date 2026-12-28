#pragma once
#include <stddef.h>

/* Internal borrowed views. Strides count doubles. Only free the original
   allocation, never a transposed or broadcast view. */
typedef struct {
    double *data;
    size_t rows, cols, rs, cs;
} AxMatrix;

static inline AxMatrix ax_view(double *p, size_t rows, size_t cols) {
    return (AxMatrix){p, rows, cols, cols, 1};
}
static inline AxMatrix ax_transpose(AxMatrix a) {
    return (AxMatrix){a.data, a.cols, a.rows, a.cs, a.rs};
}
AxMatrix ax_alloc(size_t rows, size_t cols);
/* Destination must be disjoint from inputs. Return zero on success. */
int ax_matmul(AxMatrix dst, AxMatrix a, AxMatrix b);
int ax_colsum(AxMatrix dst, AxMatrix a);
/* In-place, with singleton dimensions broadcast from a disjoint source. */
int ax_add(AxMatrix dst, AxMatrix src);
int ax_mul(AxMatrix dst, AxMatrix src);
