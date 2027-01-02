#include "conv2d.h"
#include "tensor_internal.h"

#if !defined(AXON_SCALAR) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AX_CONV_AVX2 1

/* Each lane owns a separate output column, retaining the scalar summation
   order. The caller guarantees every horizontal window is inside the image. */
__attribute__((target("avx2")))
static void interior(double *out, const double *image, const double *kernel,
                     const AxTensor *x, const AxTensor *w, AxConv2D cfg,
                     size_t top, size_t left, size_t count, double bias) {
    for (size_t z = 0; z < count; z += 4) {
        __m256d sum = _mm256_set1_pd(bias);
        for (size_t c = 0; c < x->shape[1]; ++c)
        for (size_t i = 0; i < w->shape[2]; ++i) {
            size_t row = top + i;
            if (row < cfg.pad_h || row - cfg.pad_h >= x->shape[2]) continue;
            const double *line = image + c*x->stride[1] + (row-cfg.pad_h)*x->stride[2]
                                 + left + z*cfg.stride_w;
            const double *filter = kernel + c*w->stride[1] + i*w->stride[2];
            for (size_t j = 0; j < w->shape[3]; ++j) {
                const double *p = line + j;
                /* Stride two must not read an eighth value at the right edge. */
                __m256d v = cfg.stride_w == 1 ? _mm256_loadu_pd(p)
                                               : _mm256_set_pd(p[6],p[4],p[2],p[0]);
                sum = _mm256_add_pd(sum, _mm256_mul_pd(v, _mm256_set1_pd(filter[j])));
            }
        }
        _mm256_storeu_pd(out + z, sum);
    }
}
#endif

/* Number of output columns handled by the vector kernel per row. */
size_t ax_conv2d_simd_columns(size_t width, size_t kernel, AxConv2D cfg) {
#ifdef AX_CONV_AVX2
    if ((cfg.stride_w == 1 || cfg.stride_w == 2) && kernel && kernel <= width &&
        cfg.pad_w <= (SIZE_MAX-width)/2 && __builtin_cpu_supports("avx2")) {
        size_t first = cfg.pad_w/cfg.stride_w + (cfg.pad_w%cfg.stride_w != 0);
        size_t end = (cfg.pad_w + width - kernel)/cfg.stride_w + 1;
        return (end-first)/4*4;
    }
#else
    (void)width; (void)kernel; (void)cfg;
#endif
    return 0;
}

static int extent(size_t n, size_t k, size_t pad, size_t stride, size_t *out) {
    if (!stride || pad > (SIZE_MAX - n) / 2) return -1;
    size_t padded = n + 2 * pad;
    if (padded < k) return -1;
    *out = (padded - k) / stride + 1;
    return 0;
}

int ax_conv2d_shape(AxTensor x, AxTensor w, AxConv2D cfg, size_t out[4]) {
    if (!out || !ax_valid(x, 4) || !ax_valid(w, 4) || x.shape[1] != w.shape[1])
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

int ax_conv2d_forward(AxTensor dst, AxTensor x, AxTensor w,
                      const AxTensor *bias, AxConv2D cfg) {
    size_t s[4];
    if (ax_conv2d_shape(x, w, cfg, s) || !ax_valid(dst, 4) ||
        memcmp(dst.shape, s, sizeof s) || ax_overlaps(dst, x) || ax_overlaps(dst, w) ||
        (bias && (!ax_valid(*bias, 1) || bias->count != s[1] || ax_overlaps(dst, *bias))))
        return -1;

#ifdef AX_CONV_AVX2
    size_t columns = ax_conv2d_simd_columns(x.shape[3], w.shape[3], cfg);
    size_t first = cfg.pad_w/cfg.stride_w + (cfg.pad_w%cfg.stride_w != 0);
#endif
    double *out = dst.data;
    for (size_t n = 0; n < s[0]; ++n)
    for (size_t o = 0; o < s[1]; ++o)
    for (size_t y = 0; y < s[2]; ++y)
    for (size_t z = 0; z < s[3]; ++z) {
#ifdef AX_CONV_AVX2
        if (columns && z == first) {
            interior(out, x.data+n*x.stride[0], w.data+o*w.stride[0], &x, &w,
                     cfg, y*cfg.stride_h, first*cfg.stride_w-cfg.pad_w,
                     columns, bias ? bias->data[o] : 0);
            out += columns;
            z += columns-1;
            continue;
        }
#endif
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
    if (ax_conv2d_shape(x, w, cfg, s) || !ax_valid(dy, 4) ||
        memcmp(dy.shape, s, sizeof s) || !ax_valid(dx, 4) || !ax_valid(dw, 4) ||
        memcmp(dx.shape, x.shape, sizeof s) || memcmp(dw.shape, w.shape, sizeof s) ||
        (db && (!ax_valid(*db, 1) || db->count != s[1])))
        return -1;

    AxTensor outputs[3] = {dx, dw};
    if (db) outputs[2] = *db;
    size_t count = db ? 3 : 2;
    for (size_t i = 0; i < count; ++i) {
        AxTensor t = outputs[i];
        if (ax_overlaps(t, x) || ax_overlaps(t, w) || ax_overlaps(t, dy)) return -1;
        for (size_t j = 0; j < i; ++j)
            if (ax_overlaps(t, outputs[j])) return -1;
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
