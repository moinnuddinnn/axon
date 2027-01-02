#include "pool2d.h"
#include "tensor_internal.h"
#include <math.h>

int ax_pool2d_shape(AxTensor x, AxPool2D p, size_t out[4]) {
    if (!out || !ax_valid(x, 4) || !p.kh || !p.kw || !p.sh || !p.sw ||
        p.kh > x.shape[2] || p.kw > x.shape[3] ||
        (p.mode != AX_POOL_MAX && p.mode != AX_POOL_AVG)) return -1;
    out[0] = x.shape[0];
    out[1] = x.shape[1];
    out[2] = 1 + (x.shape[2] - p.kh) / p.sh;
    out[3] = 1 + (x.shape[3] - p.kw) / p.sw;
    return 0;
}

/* Recompute max locations to avoid an auxiliary allocation. */
static size_t winner(const double *a, size_t width, AxPool2D p) {
    size_t best = 0;
    for (size_t i = 0; i < p.kh; ++i)
    for (size_t j = 0; j < p.kw; ++j) {
        size_t k = i*width + j;
        if (isnan(a[k])) return k;
        if (a[k] > a[best]) best = k;
    }
    return best;
}

/* In backward mode y holds the upstream gradient. */
static int pool(AxTensor y, AxTensor x, AxPool2D p, AxTensor *dx) {
    size_t s[4];
    if (ax_pool2d_shape(x, p, s) || !ax_valid(y, 4) ||
        memcmp(y.shape, s, sizeof s)) return -1;
    if (dx) {
        if (!ax_valid(*dx, 4) || memcmp(dx->shape, x.shape, sizeof s) ||
            ax_overlaps(*dx, x) || ax_overlaps(*dx, y)) return -1;
        memset(dx->data, 0, dx->count * sizeof(double));
    } else if (ax_overlaps(y, x)) return -1;

    const double area = (double)(p.kh * p.kw);
    size_t k = 0;
    for (size_t plane = 0; plane < s[0]*s[1]; ++plane)
    for (size_t r = 0; r < s[2]; ++r)
    for (size_t c = 0; c < s[3]; ++c, ++k) {
        size_t start = plane*x.stride[1] + r*p.sh*x.stride[2] + c*p.sw;
        if (p.mode == AX_POOL_MAX) {
            size_t at = start + winner(x.data + start, x.stride[2], p);
            if (dx) dx->data[at] += y.data[k];
            else y.data[k] = x.data[at];
        } else if (dx) {
            double g = y.data[k] / area;
            for (size_t i = 0; i < p.kh; ++i)
            for (size_t j = 0; j < p.kw; ++j)
                dx->data[start + i*x.stride[2] + j] += g;
        } else {
            double sum = 0;
            for (size_t i = 0; i < p.kh; ++i)
            for (size_t j = 0; j < p.kw; ++j)
                sum += x.data[start + i*x.stride[2] + j];
            y.data[k] = sum / area;
        }
    }
    return 0;
}

int ax_pool2d_forward(AxTensor y, AxTensor x, AxPool2D p) {
    return pool(y, x, p, NULL);
}

int ax_pool2d_backward(AxTensor dx, AxTensor x, AxTensor dy, AxPool2D p) {
    return pool(dy, x, p, &dx);
}
