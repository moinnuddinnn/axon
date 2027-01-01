#include "tensor.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

int main(void) {
    size_t shape[] = {2, 3, 4, 5};
    AxTensor t = ax_tensor_alloc(4, shape);
    assert(t.data && t.count == 120 && t.rank == 4);
    shape[0] = 1;
    assert(t.shape[0] == 2);
    assert(t.stride[0] == 60 && t.stride[1] == 20 &&
           t.stride[2] == 5 && t.stride[3] == 1);
    for (size_t i = 0; i < t.count; ++i) {
        size_t idx[] = {i / 60, i / 20 % 3, i / 5 % 4, i % 5};
        double *p = ax_tensor_at(t, 4, idx);
        assert(p == t.data + i && *p == 0);
        *p = (double)i;
    }
    for (size_t axis = 0; axis < 4; ++axis) {
        size_t idx[4] = {0};
        idx[axis] = t.shape[axis];
        assert(!ax_tensor_at(t, 4, idx));
    }
    assert(!ax_tensor_at(t, 3, shape) && !ax_tensor_at(t, 4, NULL));
    AxMatrix m = ax_tensor_flatten(t);
    assert(m.data == t.data && m.rows == 2 && m.cols == 60 && m.rs == 60 && m.cs == 1);
    AxTensor u = ax_tensor_reshape(t, 2, (size_t[]){12, 10});
    assert(u.data == t.data && u.stride[0] == 10);
    *ax_tensor_at(u, 2, (size_t[]){6, 1}) = -1;
    assert(m.data[m.rs + 1] == -1);
    assert(!ax_tensor_reshape(t, 1, (size_t[]){119}).data);
    assert(!ax_tensor_reshape(t, 1, (size_t[]){121}).data);
    free(t.data);

    double a[2] = {1, 2};
    size_t dims[] = {1, 1, 1, 1, 1, 1, 1, 2};
    AxTensor v = ax_tensor_view(a, 2, 8, dims);
    assert(v.data == a && v.stride[0] == 2);
    assert(!ax_tensor_flatten(ax_tensor_reshape(v, 1, (size_t[]){2})).data);
    assert(!ax_tensor_view(NULL, 2, 8, dims).data);
    assert(!ax_tensor_view(a, 1, 8, dims).data);
    assert(!ax_tensor_alloc(0, dims).data && !ax_tensor_alloc(9, dims).data);
    assert(!ax_tensor_alloc(1, NULL).data);
    assert(!ax_tensor_alloc(3, (size_t[]){2, 0, 3}).data);
    assert(!ax_tensor_alloc(1, (size_t[]){SIZE_MAX / sizeof(double) + 1}).data);
    assert(!ax_tensor_alloc(2, (size_t[]){SIZE_MAX / 2 + 1, 2}).data);
    return 0;
}
