#pragma once
#include "tensor.h"

typedef struct {
    size_t stride_h, stride_w, pad_h, pad_w;
} AxConv2D;

/* Contiguous NCHW input, OIHW weights, symmetric zero padding per axis.
   Returns 0 on success, -1 for invalid geometry or storage. */
int ax_conv2d_shape(AxTensor x, AxTensor w, AxConv2D cfg, size_t out[4]);
/* Cross-correlation without kernel reversal. Bias is NULL or a vector of O
   doubles. Destination is caller-owned and must be disjoint from all inputs.
   Threaded builds may create temporary workers. Validation failures leave destination data untouched. */
int ax_conv2d_forward(AxTensor dst, AxTensor x, AxTensor w,
                      const AxTensor *bias, AxConv2D cfg);

/* Differentiate sum(forward(x,w,b) * dy). Overwrite dx, dw and optional
   rank-one db with sums, without averaging. All destinations must be
   disjoint from one another and from x, w and dy. No allocations.
   Returns -1 before writing on invalid arguments, otherwise 0. */
int ax_conv2d_backward(AxTensor dx, AxTensor dw, const AxTensor *db,
                       AxTensor x, AxTensor w, AxTensor dy, AxConv2D cfg);

/* Diagnostic for the validated forward geometry. Zero means scalar only. */
size_t ax_conv2d_simd_columns(size_t width, size_t kernel, AxConv2D cfg);
