#include "conv2d.h"
#include <stdint.h>
#include <string.h>

static int valid(AxTensor t, size_t rank) {
    if (t.rank != rank || !t.data) return 0;
    AxTensor v = ax_tensor_view(t.data, t.count, rank, t.shape);
    return v.data && v.count == t.count &&
           !memcmp(v.stride, t.stride, rank * sizeof(size_t));
}

static int extent(size_t n, size_t k, size_t pad, size_t stride, size_t *out) {
    if (!stride || pad > (SIZE_MAX - n) / 2) return -1;
    size_t padded = n + 2 * pad;
    if (padded < k) return -1;
    *out = (padded - k) / stride + 1;
    return 0;
}

int ax_conv2d_shape(AxTensor x, AxTensor w, AxConv2D cfg, size_t out[4]) {
    if (!out || !valid(x, 4) || !valid(w, 4) || x.shape[1] != w.shape[1])
        return -1;
    size_t s[4] = {x.shape[0], w.shape[0]};
    if (extent(x.shape[2], w.shape[2], cfg.pad_h, cfg.stride_h, &s[2]) ||
        extent(x.shape[3], w.shape[3], cfg.pad_w, cfg.stride_w, &s[3]))
        return -1;
    size_t bytes = sizeof(double);
    for (size_t i = 0; i < 4; ++i) {
        if (s[i] > SIZE_MAX / bytes) return -1;
        bytes *= s[i];
    }
    memcpy(out, s, sizeof s);
    return 0;
}

static int overlaps(AxTensor a, AxTensor b) {
    uintptr_t p = (uintptr_t)a.data, q = (uintptr_t)b.data;
    return p <= q ? q - p < a.count * sizeof(double)
                  : p - q < b.count * sizeof(double);
}

int ax_conv2d_forward(AxTensor dst, AxTensor x, AxTensor w,
                      const AxTensor *bias, AxConv2D cfg) {
    size_t s[4];
    if (ax_conv2d_shape(x, w, cfg, s) || !valid(dst, 4) ||
        memcmp(dst.shape, s, sizeof s) || overlaps(dst, x) || overlaps(dst, w) ||
        (bias && (!valid(*bias, 1) || bias->count != s[1] || overlaps(dst, *bias))))
        return -1;

    double *out = dst.data;
    for (size_t n = 0; n < s[0]; ++n)
    for (size_t o = 0; o < s[1]; ++o)
    for (size_t y = 0; y < s[2]; ++y)
    for (size_t z = 0; z < s[3]; ++z) {
        double sum = bias ? bias->data[o] : 0;
        for (size_t c = 0; c < x.shape[1]; ++c) {
            const double *image = x.data + n*x.stride[0] + c*x.stride[1];
            const double *kernel = w.data + o*w.stride[0] + c*w.stride[1];
            for (size_t i = 0; i < w.shape[2]; ++i) {
                size_t row = y*cfg.stride_h + i;
                if (row < cfg.pad_h || row - cfg.pad_h >= x.shape[2]) continue;
                const double *line = image + (row - cfg.pad_h)*x.stride[2];
                for (size_t j = 0; j < w.shape[3]; ++j) {
                    size_t col = z*cfg.stride_w + j;
                    if (col < cfg.pad_w || col - cfg.pad_w >= x.shape[3]) continue;
                    sum += line[col - cfg.pad_w] * kernel[i*w.stride[2] + j];
                }
            }
        }
        *out++ = sum;
    }
    return 0;
}

int ax_conv2d_backward(AxTensor dx, AxTensor dw, const AxTensor *db,
                       AxTensor x, AxTensor w, AxTensor dy, AxConv2D cfg) {
    size_t s[4];
    if (ax_conv2d_shape(x, w, cfg, s) || !valid(dy, 4) ||
        memcmp(dy.shape, s, sizeof s) || !valid(dx, 4) || !valid(dw, 4) ||
        memcmp(dx.shape, x.shape, sizeof s) || memcmp(dw.shape, w.shape, sizeof s) ||
        (db && (!valid(*db, 1) || db->count != s[1])))
        return -1;

    AxTensor outputs[3] = {dx, dw};
    if (db) outputs[2] = *db;
    size_t count = db ? 3 : 2;
    for (size_t i = 0; i < count; ++i) {
        AxTensor t = outputs[i];
        if (overlaps(t, x) || overlaps(t, w) || overlaps(t, dy)) return -1;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(t, outputs[j])) return -1;
    }
    for (size_t i = 0; i < count; ++i)
        memset(outputs[i].data, 0, outputs[i].count * sizeof(double));

    const double *upstream = dy.data;
    for (size_t n = 0; n < s[0]; ++n)
    for (size_t o = 0; o < s[1]; ++o)
    for (size_t y = 0; y < s[2]; ++y)
    for (size_t z = 0; z < s[3]; ++z) {
        double g = *upstream++;
        if (db) outputs[2].data[o] += g;
        for (size_t c = 0; c < x.shape[1]; ++c) {
            size_t image = n*x.stride[0] + c*x.stride[1];
            size_t kernel = o*w.stride[0] + c*w.stride[1];
            for (size_t i = 0; i < w.shape[2]; ++i) {
                size_t row = y*cfg.stride_h + i;
                if (row < cfg.pad_h || row - cfg.pad_h >= x.shape[2]) continue;
                size_t line = image + (row - cfg.pad_h)*x.stride[2];
                for (size_t j = 0; j < w.shape[3]; ++j) {
                    size_t col = z*cfg.stride_w + j;
                    if (col < cfg.pad_w || col - cfg.pad_w >= x.shape[3]) continue;
                    size_t a = line + (col - cfg.pad_w);
                    size_t b = kernel + i*w.stride[2] + j;
                    dx.data[a] += g * w.data[b];
                    dw.data[b] += g * x.data[a];
                }
            }
        }
    }
    return 0;
}
