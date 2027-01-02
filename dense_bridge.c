#include "dense_bridge.h"
#include "tensor_internal.h"

int ax_dense_gradients(const Axon *s, AxTensor x, AxTensor targets,
                       AxTensor g, AxTensor dx) {
    if (!s || !s->p || s->n < 2 || s->n > MAXL || x.rank < 2 ||
        !ax_valid(x, x.rank) || !ax_valid(dx, x.rank) ||
        memcmp(dx.shape, x.shape, x.rank*sizeof(size_t)) ||
        !ax_valid(targets, 2) || !ax_valid(g, 1)) return AX_INVALID;

    AxMatrix flat = ax_tensor_flatten(x);
    if (flat.rows > PTRDIFF_MAX || flat.cols != (size_t)s->size[0] ||
        targets.shape[0] != flat.rows ||
        targets.shape[1] != (size_t)s->size[s->n-1] ||
        g.count != (size_t)s->np || ax_overlaps(g, dx)) return AX_INVALID;
    AxTensor weights = ax_tensor_view(s->p, g.count, 1, g.shape);
    if (ax_overlaps(dx, x) || ax_overlaps(dx, targets) || ax_overlaps(dx, weights) ||
        ax_overlaps(g, x) || ax_overlaps(g, targets) || ax_overlaps(g, weights))
        return AX_INVALID;

    return axon_gradients_with_input(s, flat.data, targets.data,
                                     (ptrdiff_t)flat.rows, g.data, dx.data);
}
