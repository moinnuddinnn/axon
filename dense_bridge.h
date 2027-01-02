#pragma once
#include "axon_core.h"
#include "tensor.h"

/* Flatten contiguous features after the batch axis. Targets are [N, outputs],
   g is [np], and dx has the original feature shape. Both gradients are
   overwritten and already averaged over N. Dropout is disabled. */
int ax_dense_gradients(const Axon *s, AxTensor x, AxTensor targets,
                       AxTensor g, AxTensor dx);
