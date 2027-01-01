#pragma once
#include "tensor.h"

typedef enum { AX_POOL_MAX, AX_POOL_AVG } AxPoolMode;
typedef struct {
    size_t kh, kw, sh, sw;
    AxPoolMode mode;
} AxPool2D;

/* NCHW, no padding. Only complete windows contribute. First row-major
   maximum wins ties. Reuse the unchanged forward input for backward.
   Destinations must be disjoint from inputs and are overwritten.
   Returns 0 on success or -1 before writing for invalid arguments. */
int ax_pool2d_shape(AxTensor x, AxPool2D cfg, size_t out[4]);
int ax_pool2d_forward(AxTensor y, AxTensor x, AxPool2D cfg);
int ax_pool2d_backward(AxTensor dx, AxTensor x, AxTensor dy, AxPool2D cfg);
