#pragma once
#include "matrix.h"

/* Internal contiguous row-major doubles. Image batches use N,C,H,W.
   Only ax_tensor_alloc owns storage: free its original data pointer once,
   after all borrowed views expire. Treat layout fields as read-only.
   Constructors return a zero tensor (data == NULL) on failure. */
enum { AX_MAX_RANK = 8 };
typedef struct {
    double *data;
    size_t rank, count;
    size_t shape[AX_MAX_RANK], stride[AX_MAX_RANK];
} AxTensor;

/* Rank 1..8, positive extents. Allocation initializes elements to zero. */
AxTensor ax_tensor_alloc(size_t rank, const size_t *shape);
/* Capacity is measured in doubles. The caller retains ownership. */
AxTensor ax_tensor_view(double *data, size_t capacity, size_t rank, const size_t *shape);
AxTensor ax_tensor_reshape(AxTensor src, size_t rank, const size_t *shape);
/* Checked access returns NULL on rank mismatch or out-of-bounds indices. */
double *ax_tensor_at(AxTensor t, size_t rank, const size_t *indices);
/* Borrow an N x features matrix, preserving the first axis. Requires rank >= 2. */
AxMatrix ax_tensor_flatten(AxTensor t);
