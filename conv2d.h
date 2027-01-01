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
   No allocations. Validation failures leave destination data untouched. */
int ax_conv2d_forward(AxTensor dst, AxTensor x, AxTensor w,
                      const AxTensor *bias, AxConv2D cfg);
