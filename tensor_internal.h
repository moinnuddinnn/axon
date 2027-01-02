#pragma once
#include "tensor.h"
#include <stdint.h>
#include <string.h>

static inline int ax_valid(AxTensor t, size_t rank) {
    if (t.rank != rank || !t.data) return 0;
    AxTensor v = ax_tensor_view(t.data, t.count, rank, t.shape);
    return v.data && v.count == t.count &&
           !memcmp(v.stride, t.stride, rank * sizeof(size_t));
}

static inline int ax_overlaps(AxTensor a, AxTensor b) {
    uintptr_t p = (uintptr_t)a.data, q = (uintptr_t)b.data;
    return p <= q ? q - p < a.count * sizeof(double)
                  : p - q < b.count * sizeof(double);
}
