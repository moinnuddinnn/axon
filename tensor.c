#include "tensor.h"
#include <stdint.h>
#include <stdlib.h>

static AxTensor layout(size_t rank, const size_t *shape) {
    AxTensor t = {0};
    if (!shape || !rank || rank > AX_MAX_RANK) return t;
    t.rank = rank;
    t.count = 1;
    for (size_t i = rank; i-- > 0;) {
        if (!shape[i] || t.count > SIZE_MAX / sizeof(double) / shape[i])
            return (AxTensor){0};
        t.shape[i] = shape[i];
        t.stride[i] = t.count;
        t.count *= shape[i];
    }
    return t;
}

AxTensor ax_tensor_alloc(size_t rank, const size_t *shape) {
    AxTensor t = layout(rank, shape);
    if (!t.count) return t;
    t.data = calloc(t.count, sizeof(double));
    return t.data ? t : (AxTensor){0};
}

AxTensor ax_tensor_view(double *data, size_t capacity, size_t rank, const size_t *shape) {
    AxTensor t = layout(rank, shape);
    if (!data || !t.count || t.count > capacity) return (AxTensor){0};
    t.data = data;
    return t;
}

AxTensor ax_tensor_reshape(AxTensor src, size_t rank, const size_t *shape) {
    AxTensor t = ax_tensor_view(src.data, src.count, rank, shape);
    return t.count == src.count ? t : (AxTensor){0};
}

double *ax_tensor_at(AxTensor t, size_t rank, const size_t *indices) {
    if (!t.data || !indices || !rank || rank != t.rank || rank > AX_MAX_RANK)
        return NULL;
    size_t offset = 0;
    for (size_t i = 0; i < rank; ++i) {
        if (indices[i] >= t.shape[i]) return NULL;
        offset += indices[i] * t.stride[i];
    }
    return t.data + offset;
}

AxMatrix ax_tensor_flatten(AxTensor t) {
    if (!t.data || t.rank < 2 || !t.shape[0]) return (AxMatrix){0};
    return ax_view(t.data, t.shape[0], t.count / t.shape[0]);
}
